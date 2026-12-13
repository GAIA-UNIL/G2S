.PHONY: test
test: out/g2s_cuda.so out/selection
	cd out && ./selection

out/g2s_cuda.so: mock.cpp
	mkdir -p out
	$(CXX) -std=c++17 -shared -fPIC $< -o $@

out/selection: selection.cpp ../../include/qsCuda.hpp
	mkdir -p out
	$(CXX) -std=c++17 -I../../include $< -ldl -o $@
