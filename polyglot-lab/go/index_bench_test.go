package main

import "testing"

// Index-build benchmarks on a deterministic synthetic corpus. Numbers are
// machine-dependent (CPU count, load, Go version): compare serial vs
// concurrent on the same machine, do not treat them as absolute claims.
//
//	go test -run '^$' -bench BuildIndex -benchmem ./...

var benchSink index

func BenchmarkBuildIndexSerial(b *testing.B) {
	raws := syntheticCorpus(5000)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		benchSink = buildIndexSerial(raws)
	}
}

func benchmarkBuildIndexConcurrent(b *testing.B, workers int) {
	raws := syntheticCorpus(5000)
	b.ReportAllocs()
	b.ResetTimer()
	for i := 0; i < b.N; i++ {
		benchSink = buildIndexConcurrent(raws, workers)
	}
}

func BenchmarkBuildIndexConcurrent2(b *testing.B)  { benchmarkBuildIndexConcurrent(b, 2) }
func BenchmarkBuildIndexConcurrent4(b *testing.B)  { benchmarkBuildIndexConcurrent(b, 4) }
func BenchmarkBuildIndexConcurrent8(b *testing.B)  { benchmarkBuildIndexConcurrent(b, 8) }
func BenchmarkBuildIndexConcurrent16(b *testing.B) { benchmarkBuildIndexConcurrent(b, 16) }
