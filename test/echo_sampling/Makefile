.PHONY: check clean

check: check_offsets
	./check_offsets

check_offsets: check_offsets.cpp ../../include/echoOffsets.hpp ../../include/simulationPath.hpp ../../include/radiusPath.hpp ../../include/DataImage.hpp ../../include/qsTransformUtils.hpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -O3 -std=c++17 -UNDEBUG -I../../include $< -o $@

clean:
	$(RM) check_offsets
