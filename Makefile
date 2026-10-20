# File: Makefile
# Authors: TriCore Group 17 (CSC14120 - VNU-HCMUS)
# External sources adapted from: none
# Purpose: Makefile to build the panorama stitcher executable using nvcc

NVCC ?= nvcc
NVCCFLAGS ?= -O2 -std=c++17 -Iinclude -Isrc -Wno-deprecated-gpu-targets

SRCS = src/main.cu \
       src/stb_impl.cpp \
       src/v0_sequential.cpp \
       src/v0_stage1_3.cpp \
       src/v0_stage4_5.cpp \
       src/v0_stage6.cpp \
       src/eval_homography.cpp

TARGET = stitch

all: $(TARGET)

$(TARGET): $(SRCS)
	@echo "Checking stb headers..."
	@if [ ! -f "include/stb_image.h" ]; then bash scripts/fetch_stb.sh; fi
	@echo "Compiling with $(NVCC)..."
	$(NVCC) $(NVCCFLAGS) $(SRCS) -o $(TARGET)
	@echo "Build complete: $(TARGET)"

clean:
	rm -f $(TARGET) *.o *.obj *.exp *.lib
	@echo "Cleaned build artifacts."

.PHONY: all clean
