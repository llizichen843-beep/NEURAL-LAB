// Go implementation of Polyglot BM25 Specification v1.
package main

import (
	"bufio"
	"fmt"
	"math"
	"os"
	"sort"
	"strconv"
	"strings"
	"unicode"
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
		case unicode.IsLetter(r) && r < 128 || unicode.IsDigit(r):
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

func search(corpusPath, query string, topK int) ([]result, error) {
	file, err := os.Open(corpusPath)
	if err != nil {
		return nil, err
	}
	defer file.Close()

	var docs []document
	scanner := bufio.NewScanner(file)
	scanner.Buffer(make([]byte, 1024*1024), 1024*1024)
	for scanner.Scan() {
		line := strings.TrimRight(scanner.Text(), "\r")
		if strings.TrimSpace(line) == "" {
			continue
		}
		parts := strings.SplitN(line, "\t", 3)
		if len(parts) < 3 {
			continue
		}
		title := tokenize(parts[1])
		tokens := append(append(append([]string{}, title...), title...), tokenize(parts[2])...)
		counts := map[string]int{}
		for _, token := range tokens {
			counts[token]++
		}
		docs = append(docs, document{parts[0], counts, len(tokens)})
	}
	if err := scanner.Err(); err != nil {
		return nil, err
	}
	if len(docs) == 0 {
		return nil, nil
	}

	totalLen := 0
	df := map[string]int{}
	for _, doc := range docs {
		totalLen += doc.length
		for term := range doc.counts {
			df[term]++
		}
	}
	avgLen := float64(totalLen) / float64(len(docs))

	seen := map[string]bool{}
	var queryTerms []string
	for _, term := range tokenize(query) {
		if !seen[term] {
			seen[term] = true
			queryTerms = append(queryTerms, term)
		}
	}
	sort.Strings(queryTerms)

	var results []result
	for _, doc := range docs {
		score := 0.0
		for _, term := range queryTerms {
			tf := doc.counts[term]
			if tf == 0 {
				continue
			}
			docFreq := float64(df[term])
			idf := math.Log(1 + (float64(len(docs))-docFreq+0.5)/(docFreq+0.5))
			score += idf * float64(tf) * (k1 + 1) /
				(float64(tf) + k1*(1-b+b*float64(doc.length)/avgLen))
		}
		if score > 0 {
			results = append(results, result{doc.id, score})
		}
	}
	sort.Slice(results, func(i, j int) bool {
		if results[i].score != results[j].score {
			return results[i].score > results[j].score
		}
		return results[i].id < results[j].id
	})
	if len(results) > topK {
		results = results[:topK]
	}
	return results, nil
}

func main() {
	if len(os.Args) < 3 {
		fmt.Fprintln(os.Stderr, "usage: engine <corpus.tsv> <query> [top_k]")
		os.Exit(2)
	}
	topK := 5
	if len(os.Args) > 3 {
		topK, _ = strconv.Atoi(os.Args[3])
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
