// Go implementation of Polyglot BM25 Specification v1.
package main

import (
	"fmt"
	"os"
	"runtime"
	"strconv"
	"strings"
)

const (
	k1 = 1.5
	b  = 0.75
)

func isHan(r rune) bool {
	return (r >= 0x3400 && r <= 0x4DBF) || (r >= 0x4E00 && r <= 0x9FFF)
}

func tokenize(text string) []string {
	var tokens []string
	runes := []rune(strings.ToLower(text))
	for i := 0; i < len(runes); {
		r := runes[i]
		switch {
		// Spec: only [a-z0-9] runs are tokens; everything else (including
		// non-ASCII digits such as '５' or '٣', for which unicode.IsDigit
		// is true) is a separator. The case predicate must match the
		// inner loop exactly, otherwise i never advances and tokenize
		// loops forever appending empty tokens.
		case (r >= 'a' && r <= 'z') || (r >= '0' && r <= '9'):
			start := i
			for i < len(runes) && ((runes[i] >= 'a' && runes[i] <= 'z') ||
				(runes[i] >= '0' && runes[i] <= '9')) {
				i++
			}
			tokens = append(tokens, string(runes[start:i]))
		case isHan(r):
			start := i
			for i < len(runes) && isHan(runes[i]) {
				i++
			}
			for j := start; j < i; j++ {
				tokens = append(tokens, string(runes[j]))
			}
			for j := start; j+1 < i; j++ {
				tokens = append(tokens, string(runes[j:j+2]))
			}
		default:
			i++
		}
	}
	return tokens
}

type document struct {
	id     string
	counts map[string]int
	length int
}

type result struct {
	id    string
	score float64
}

// search parses the corpus, builds the index concurrently (result is
// identical to the serial build; see buildIndexConcurrent) and scores it.
func search(corpusPath, query string, topK int) ([]result, error) {
	raws, err := parseCorpus(corpusPath)
	if err != nil {
		return nil, err
	}
	if len(raws) == 0 {
		return nil, nil
	}
	idx := buildIndexConcurrent(raws, runtime.NumCPU())
	return searchIndex(idx, query, topK), nil
}

// parseTopK implements the spec's top_k parsing: missing or
// non-numeric keeps the default of 5. Only an optional sign followed
// by ASCII digits is numeric (so "3.5", "3abc", " 3", "1_0" and ""
// are non-numeric, matching the Rust engine's historical
// parse_top_k). A numeric value too large for int clamps: Atoi
// returns the clamped max/min alongside ErrRange, which we keep.
func parseTopK(arg string, present bool) int {
	if !present {
		return 5
	}
	digits := strings.TrimPrefix(strings.TrimPrefix(arg, "+"), "-")
	if digits == "" {
		return 5
	}
	for i := 0; i < len(digits); i++ {
		if digits[i] < '0' || digits[i] > '9' {
			return 5
		}
	}
	topK, _ := strconv.Atoi(arg)
	return topK
}

func main() {
	if len(os.Args) < 3 {
		fmt.Fprintln(os.Stderr, "usage: engine <corpus.tsv> <query> [top_k]")
		os.Exit(2)
	}
	topK := 5
	if len(os.Args) > 3 {
		topK = parseTopK(os.Args[3], true)
	}
	results, err := search(os.Args[1], os.Args[2], topK)
	if err != nil {
		fmt.Fprintln(os.Stderr, err)
		os.Exit(2)
	}
	for _, r := range results {
		fmt.Printf("%s\t%.6f\n", r.id, r.score)
	}
}
