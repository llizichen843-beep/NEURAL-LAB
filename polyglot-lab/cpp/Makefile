CXX ?= g++
CXXFLAGS ?= -O2 -std=c++17 -Wall -Wextra

engine: engine.cpp
	$(CXX) $(CXXFLAGS) -o engine engine.cpp

# WebAssembly build: exports bm25_term_score, no libc required.
CXX_WASM ?= clang++
wasm: engine.wasm
engine.wasm: engine.cpp
	$(CXX_WASM) --target=wasm32 -O2 -std=c++17 -DPOLYGLOT_WASM -nostdlib \
		-Wl,--no-entry -Wl,--export=bm25_term_score -o engine.wasm engine.cpp

test: engine
	./engine ../data/corpus.tsv "Rust 内存安全" 1 | grep -q "^rust"

clean:
	rm -f engine engine.wasm

.PHONY: wasm test clean
