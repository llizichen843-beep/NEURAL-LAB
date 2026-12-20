package main

import (
	"fmt"
	"reflect"
	"testing"
)

// syntheticCorpus builds a deterministic corpus mixing Chinese and English
// terms so tokenization, title weighting and df counting all get exercised.
func syntheticCorpus(n int) []rawDocument {
	topics := []string{"检索增强生成", "并发索引", "内存安全", "静态类型", "向量数据库", "goroutine channel", "bm25 ranking", "tokenizer 分词"}
	raws := make([]rawDocument, n)
	for i := range raws {
		topic := topics[i%len(topics)]
		raws[i] = rawDocument{
			id:    fmt.Sprintf("doc-%04d", i),
			title: fmt.Sprintf("%s 入门 %d", topic, i%7),
			body: fmt.Sprintf("%s 是本文主题。并发构建索引时结果必须与串行一致，"+
				"document %d mentions %s and ranking score %d times ranking.",
				topic, i, topic, i%5),
		}
	}
	return raws
}

func TestConcurrentIndexMatchesSerial(t *testing.T) {
	raws := syntheticCorpus(257) // not divisible by the worker counts below
	serial := buildIndexSerial(raws)
	for _, workers := range []int{1, 2, 3, 4, 8, 64, 1000} {
		got := buildIndexConcurrent(raws, workers)
		if !reflect.DeepEqual(got.docs, serial.docs) {
			t.Fatalf("workers=%d: docs differ from serial build", workers)
		}
		if !reflect.DeepEqual(got.df, serial.df) {
			t.Fatalf("workers=%d: df differs from serial build", workers)
		}
		if got.avgLen != serial.avgLen {
			t.Fatalf("workers=%d: avgLen %v != serial %v", workers, got.avgLen, serial.avgLen)
		}
	}
}

func TestConcurrentIndexDefaultWorkers(t *testing.T) {
	raws := syntheticCorpus(64)
	serial := buildIndexSerial(raws)
	for _, workers := range []int{0, -1} {
		got := buildIndexConcurrent(raws, workers)
		if !reflect.DeepEqual(got.docs, serial.docs) || !reflect.DeepEqual(got.df, serial.df) {
			t.Fatalf("workers=%d: result differs from serial build", workers)
		}
	}
}

func TestConcurrentIndexEmptyCorpus(t *testing.T) {
	for _, raws := range [][]rawDocument{nil, {}} {
		got := buildIndexConcurrent(raws, 4)
		if len(got.docs) != 0 || len(got.df) != 0 || got.avgLen != 0 {
			t.Fatalf("empty corpus: unexpected index %+v", got)
		}
		if results := searchIndex(got, "并发", 5); len(results) != 0 {
			t.Fatalf("empty corpus: unexpected results %+v", results)
		}
	}
}

func TestConcurrentSearchMatchesSerialSearch(t *testing.T) {
	raws := syntheticCorpus(500)
	serial := buildIndexSerial(raws)
	concurrent := buildIndexConcurrent(raws, 8)
	for _, query := range []string{"并发索引", "goroutine channel", "内存安全 ranking", "不存在的词组xyz"} {
		want := searchIndex(serial, query, 10)
		got := searchIndex(concurrent, query, 10)
		if !reflect.DeepEqual(got, want) {
			t.Fatalf("query %q: concurrent results %+v != serial %+v", query, got, want)
		}
	}
}
