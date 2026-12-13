.PHONY: test benchmark

PYTHON ?= python3

test:
	$(PYTHON) check_cache.py

benchmark: out/benchmark_hash
	./out/benchmark_hash

out/benchmark_hash: benchmark_hash.cpp ../../include/cacheKey.hpp ../../include/picosha2.h ../../include/third_party/xxhash/xxhash.h
	@mkdir -p $(@D)
	$(CXX) -O3 -std=c++17 -I../../include $< -o $@
