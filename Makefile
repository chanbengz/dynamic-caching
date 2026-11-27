CXX ?= clang++
XCRUN ?= xcrun
SDK ?= macosx

CPPFLAGS := -Iinclude
CXXFLAGS ?= -std=c++17 -O2 -Wall -Wextra
FRAMEWORKS := -framework Metal -framework Foundation -framework QuartzCore
BUILD := build

.DELETE_ON_ERROR:

all: $(BUILD)/counter $(BUILD)/cache_primitive $(BUILD)/m4_cache_map $(BUILD)/m4_cache_fine $(BUILD)/m4_sram_probe $(BUILD)/m4_dynamic_dissect $(BUILD)/m4_private_paging $(BUILD)/m4_paging_and_pool $(BUILD)/m4_topology_occ $(BUILD)/m4_slice_map $(BUILD)/m4_final_verify $(BUILD)/m4_occ_exact $(BUILD)/dump_agx $(BUILD)/ioreport_spill

$(BUILD):
	mkdir -p $@

$(BUILD)/metal_context.o: src/metal_context.cpp include/common.hpp include/metal_context.hpp | $(BUILD)
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) -c $< -o $@

$(BUILD)/counter: src/counter.cpp $(BUILD)/metal_context.o $(BUILD)/counter.metallib
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) src/counter.cpp $(BUILD)/metal_context.o $(FRAMEWORKS) -o $@

$(BUILD)/cache_primitive: src/cache_primitive.cpp $(BUILD)/metal_context.o $(BUILD)/cache_primitive.metallib include/stats.hpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) src/cache_primitive.cpp $(BUILD)/metal_context.o $(FRAMEWORKS) -o $@

$(BUILD)/m4_cache_map: src/m4_cache_map.cpp $(BUILD)/metal_context.o $(BUILD)/m4_cache_map.metallib include/stats.hpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) src/m4_cache_map.cpp $(BUILD)/metal_context.o $(FRAMEWORKS) -o $@

$(BUILD)/m4_cache_fine: src/m4_cache_fine.cpp $(BUILD)/metal_context.o $(BUILD)/m4_cache_fine.metallib include/stats.hpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) src/m4_cache_fine.cpp $(BUILD)/metal_context.o $(FRAMEWORKS) -o $@

$(BUILD)/m4_sram_probe: src/m4_sram_probe.cpp $(BUILD)/metal_context.o $(BUILD)/m4_sram_probe.metallib
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) src/m4_sram_probe.cpp $(BUILD)/metal_context.o $(FRAMEWORKS) -o $@

$(BUILD)/m4_dynamic_dissect: src/m4_dynamic_dissect.cpp $(BUILD)/metal_context.o $(BUILD)/m4_dynamic_dissect.metallib
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) src/m4_dynamic_dissect.cpp $(BUILD)/metal_context.o $(FRAMEWORKS) -o $@

$(BUILD)/m4_private_paging: src/m4_private_paging.cpp $(BUILD)/metal_context.o $(BUILD)/m4_private_paging.metallib include/stats.hpp
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) src/m4_private_paging.cpp $(BUILD)/metal_context.o $(FRAMEWORKS) -o $@

$(BUILD)/m4_paging_and_pool: src/m4_paging_and_pool.cpp $(BUILD)/metal_context.o $(BUILD)/m4_paging_and_pool.metallib
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) src/m4_paging_and_pool.cpp $(BUILD)/metal_context.o $(FRAMEWORKS) -o $@

$(BUILD)/m4_topology_occ: src/m4_topology_occ.cpp $(BUILD)/metal_context.o $(BUILD)/m4_topology_occ.metallib
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) src/m4_topology_occ.cpp $(BUILD)/metal_context.o $(FRAMEWORKS) -o $@

$(BUILD)/m4_slice_map: src/m4_slice_map.cpp $(BUILD)/metal_context.o $(BUILD)/m4_slice_map.metallib
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) src/m4_slice_map.cpp $(BUILD)/metal_context.o $(FRAMEWORKS) -o $@

$(BUILD)/m4_final_verify: src/m4_final_verify.cpp $(BUILD)/metal_context.o $(BUILD)/m4_final_verify.metallib
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) src/m4_final_verify.cpp $(BUILD)/metal_context.o $(FRAMEWORKS) -o $@

$(BUILD)/m4_occ_exact: src/m4_occ_exact.cpp $(BUILD)/metal_context.o $(BUILD)/m4_occ_exact.metallib
	$(CXX) $(CPPFLAGS) $(CXXFLAGS) src/m4_occ_exact.cpp $(BUILD)/metal_context.o $(FRAMEWORKS) -o $@

$(BUILD)/dump_agx: src/dump_agx.mm | $(BUILD)
	$(CXX) -fobjc-arc -O2 -framework Foundation -framework Metal $< -o $@

$(BUILD)/ioreport_spill: src/ioreport_spill.mm | $(BUILD)
	$(CXX) -fobjc-arc -O2 -framework Foundation -framework IOKit -lIOReport $< -o $@

$(BUILD)/%.air: shaders/%.metal shaders/agx_timer.h | $(BUILD)
	$(XCRUN) -sdk $(SDK) metal -Ishaders -c $< -o $@

$(BUILD)/%.metallib: $(BUILD)/%.air
	$(XCRUN) -sdk $(SDK) metallib -o $@ $<

run-counter: $(BUILD)/counter
	./$(BUILD)/counter

run-cache: $(BUILD)/cache_primitive
	./$(BUILD)/cache_primitive

run: all
	./$(BUILD)/counter
	./$(BUILD)/cache_primitive

clean:
	rm -rf $(BUILD)

.PHONY: all run run-counter run-cache clean
