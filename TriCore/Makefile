# File: Makefile
# Tác giả: Nhóm 17 - TriCore (CSC14120)
# Mục đích: Biên dịch chương trình ghép ảnh panorama (stitch) hỗ trợ cả 4 phiên bản V0, V1, V2, V3

NVCC ?= nvcc
NVCCFLAGS ?= -O3 -std=c++17 -Iinclude -Isrc --fmad=false -Wno-deprecated-gpu-targets -DTRICORE_CUDA_AVAILABLE=1

CXX ?= g++
CXXFLAGS ?= -O2 -std=c++17 -Iinclude -Isrc -DTRICORE_CUDA_AVAILABLE=0

# Toàn bộ mã nguồn phục vụ biên dịch với nvcc
SRCS = src/main.cu \
       src/stb_impl.cpp \
       src/verify_dump.cpp \
       src/v0_sequential.cpp \
       src/v0_stage1_3.cpp \
       src/v0_stage4_5.cpp \
       src/v0_stage6.cpp \
       src/eval_homography.cpp \
       src/v1_pipeline.cu \
       src/v2_pipeline.cu \
       src/v3_pipeline.cu

# Mã nguồn CPU thuần phục vụ fallback g++ khi không có GPU SDK
CPU_SRCS = src/main.cu \
           src/stb_impl.cpp \
           src/verify_dump.cpp \
           src/v0_sequential.cpp \
           src/v0_stage1_3.cpp \
           src/v0_stage4_5.cpp \
           src/v0_stage6.cpp \
           src/eval_homography.cpp

TARGET = stitch
TARGET_CPU = stitch_cpu

all: $(TARGET)

$(TARGET): $(SRCS)
	@echo "Checking stb headers..."
	@if [ ! -f "include/stb_image.h" ]; then bash scripts/fetch_stb.sh; fi
	@echo "Compiling with $(NVCC)..."
	$(NVCC) $(NVCCFLAGS) $(SRCS) -o $(TARGET)
	@echo "Build complete: $(TARGET)"

cpu: $(TARGET_CPU)

$(TARGET_CPU): $(CPU_SRCS)
	@echo "Compiling CPU fallback with $(CXX)..."
	$(CXX) $(CXXFLAGS) -x c++ $(CPU_SRCS) -o $(TARGET_CPU)
	@echo "Build CPU fallback complete: $(TARGET_CPU)"

clean:
	rm -f $(TARGET) $(TARGET_CPU) *.o *.obj *.exp *.lib
	@echo "Cleaned build artifacts."

.PHONY: all cpu clean
