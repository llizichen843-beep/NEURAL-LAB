package main

import (
	"bufio"
	"math"
	"os"
	"runtime"
	"sort"
	"strings"
	"sync"
)

// rawDocument is one parsed corpus line before tokenization.
type rawDocument struct {
	id    string
	title string
	body  string
}

// index is a built BM25 index: per-document term counts plus the corpus
// statistics (document frequency and average length) scoring needs.
type index struct {
	docs   []document
	df     map[string]int
	avgLen float64
}

func parseCorpus(corpusPath string) ([]rawDocument, error) {
	file, err := os.Open(corpusPath)
	if err != nil {
		return nil, err
	}
	defer file.Close()

	var raws []rawDocument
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
		raws = append(raws, rawDocument{id: parts[0], title: parts[1], body: parts[2]})
	}
	if err := scanner.Err(); err != nil {
		return nil, err
	}
	return raws, nil
}

// buildDocument tokenizes one document; title terms count twice, per spec.
func buildDocument(raw rawDocument) document {
	title := tokenize(raw.title)
	tokens := append(append(append([]string{}, title...), title...), tokenize(raw.body)...)
	counts := map[string]int{}
	for _, token := range tokens {
		counts[token]++
	}
	return document{id: raw.id, counts: counts, length: len(tokens)}
}

func finishIndex(docs []document, df map[string]int, totalLen int) index {
	avgLen := 0.0
	if len(docs) > 0 {
		avgLen = float64(totalLen) / float64(len(docs))
	}
	return index{docs: docs, df: df, avgLen: avgLen}
}

// buildIndexSerial is the reference build: one goroutine, corpus order.
func buildIndexSerial(raws []rawDocument) index {
	docs := make([]document, 0, len(raws))
	df := map[string]int{}
	totalLen := 0
	for _, raw := range raws {
		doc := buildDocument(raw)
		docs = append(docs, doc)
		totalLen += doc.length
		for term := range doc.counts {
			df[term]++
		}
	}
	return finishIndex(docs, df, totalLen)
}

// buildIndexConcurrent builds the same index with a worker pool. The corpus
// is split into contiguous chunks; each worker tokenizes its chunk into its
// own docs slice and local df map (no shared mutable state), then the
// partials are merged in chunk order, so the result is identical to
// buildIndexSerial: same doc order, same df, same avgLen. workers <= 0
// means runtime.NumCPU(); workers is capped at the corpus size.
func buildIndexConcurrent(raws []rawDocument, workers int) index {
	if len(raws) == 0 {
		return finishIndex([]document{}, map[string]int{}, 0)
	}
	if workers <= 0 {
		workers = runtime.NumCPU()
	}
	if workers > len(raws) {
		workers = len(raws)
	}
	if workers == 1 {
		return buildIndexSerial(raws)
	}

	type partial struct {
		docs     []document
		df       map[string]int
		totalLen int
	}
	partials := make([]partial, workers)
	chunk := (len(raws) + workers - 1) / workers
	var wg sync.WaitGroup
	for w := 0; w < workers; w++ {
		start := w * chunk
		if start >= len(raws) {
			break
		}
		end := start + chunk
		if end > len(raws) {
			end = len(raws)
		}
		wg.Add(1)
		go func(slot int, part []rawDocument) {
			defer wg.Done()
			docs := make([]document, 0, len(part))
			df := map[string]int{}
			totalLen := 0
			for _, raw := range part {
				doc := buildDocument(raw)
				docs = append(docs, doc)
				totalLen += doc.length
				for term := range doc.counts {
					df[term]++
				}
			}
			partials[slot] = partial{docs: docs, df: df, totalLen: totalLen}
		}(w, raws[start:end])
	}
	wg.Wait()

	docs := make([]document, 0, len(raws))
	df := map[string]int{}
	totalLen := 0
	for _, p := range partials {
		docs = append(docs, p.docs...)
		totalLen += p.totalLen
		for term, count := range p.df {
			df[term] += count
		}
	}
	return finishIndex(docs, df, totalLen)
}

func searchIndex(idx index, query string, topK int) []result {
	// Spec: topK <= 0 means no results (and must not panic on slicing).
	if topK <= 0 || len(idx.docs) == 0 {
		return nil
	}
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
	for _, doc := range idx.docs {
		score := 0.0
		for _, term := range queryTerms {
			tf := doc.counts[term]
			if tf == 0 {
				continue
			}
			docFreq := float64(idx.df[term])
			idf := math.Log(1 + (float64(len(idx.docs))-docFreq+0.5)/(docFreq+0.5))
			score += idf * float64(tf) * (k1 + 1) /
				(float64(tf) + k1*(1-b+b*float64(doc.length)/idx.avgLen))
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
	return results
}
