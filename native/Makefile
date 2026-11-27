CC ?= cc
NVCC ?= nvcc
HIPCC ?= hipcc
CFLAGS ?= -O2 -Wall -Wextra -std=c11
NVCCFLAGS ?= -O2
HIPFLAGS ?= -O2
BUILD := build
INCLUDES := -Iinclude
HEADERS := include/lightformer.h include/rmsnorm_internal.h include/rmsnorm_values.h include/tensor_values.h
GPU_HEADERS := $(HEADERS) gpu/rmsnorm_kernel.h

.PHONY: cpu cuda rocm test test-cuda test-rocm
cpu: $(BUILD)/liblightformer_cpu.a
cuda: $(BUILD)/liblightformer_cuda.a
rocm: $(BUILD)/liblightformer_hip.a

$(BUILD):
	mkdir -p $@

$(BUILD)/cpu.o: cpu/rmsnorm.c $(HEADERS) | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(INCLUDES) -c $< -o $@

$(BUILD)/cuda.o: cuda/rmsnorm.cu $(GPU_HEADERS) | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $(INCLUDES) -c $< -o $@

$(BUILD)/hip.o: rocm/rmsnorm.hip $(GPU_HEADERS) | $(BUILD)
	$(HIPCC) $(HIPFLAGS) $(INCLUDES) -c $< -o $@

$(BUILD)/model_format.o: models/rmsnorm.c include/lightformer.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(INCLUDES) -fPIC -c $< -o $@

$(BUILD)/linear.o: cpu/linear.c $(HEADERS) | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(INCLUDES) -fPIC -c $< -o $@

$(BUILD)/liblightformer_cpu.a: $(BUILD)/cpu.o $(BUILD)/linear.o $(BUILD)/model_format.o
	$(AR) rcs $@ $^

$(BUILD)/liblightformer_%.a: $(BUILD)/%.o $(BUILD)/model_format.o
	$(AR) rcs $@ $^

$(BUILD)/test_cpu: tests/test_rmsnorm.c $(BUILD)/liblightformer_cpu.a
	$(CC) $(CFLAGS) $(INCLUDES) $^ -lm -o $@

$(BUILD)/test_cuda.o: tests/test_rmsnorm.c include/lightformer.h | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $(INCLUDES) -DLF_TEST_CUDA -x cu -c $< -o $@

$(BUILD)/test_cuda: $(BUILD)/test_cuda.o $(BUILD)/liblightformer_cuda.a
	$(NVCC) $(NVCCFLAGS) $^ -o $@

$(BUILD)/test_hip.o: tests/test_rmsnorm.c include/lightformer.h | $(BUILD)
	$(HIPCC) $(HIPFLAGS) $(INCLUDES) -DLF_TEST_HIP -x hip -c $< -o $@

$(BUILD)/test_hip: $(BUILD)/test_hip.o $(BUILD)/liblightformer_hip.a
	$(HIPCC) $(HIPFLAGS) $^ -o $@

test: $(BUILD)/test_cpu
	$<
test-cuda: $(BUILD)/test_cuda
	$<
test-rocm: $(BUILD)/test_hip
	$<


# Optional shared libraries for FFI callers, including the reference tests.
$(BUILD)/liblightformer_cpu.so: cpu/rmsnorm.c $(HEADERS) $(BUILD)/linear.o $(BUILD)/model_format.o | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(INCLUDES) -fPIC -shared $< $(BUILD)/linear.o $(BUILD)/model_format.o -lm -o $@

$(BUILD)/liblightformer_cuda.so: cuda/rmsnorm.cu $(GPU_HEADERS) $(BUILD)/model_format.o | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $(INCLUDES) -Xcompiler=-fPIC -shared $< $(BUILD)/model_format.o -o $@

$(BUILD)/liblightformer_hip.so: rocm/rmsnorm.hip $(GPU_HEADERS) $(BUILD)/model_format.o | $(BUILD)
	$(HIPCC) $(HIPFLAGS) $(INCLUDES) -fPIC -shared $< $(BUILD)/model_format.o -o $@

CLI_SRC := checkpoint/main.c checkpoint/json.c checkpoint/reader.c \
           generation/generate.c models/common/decoder.c models/common/attention.c \
           models/llama/forward.c models/qwen3_5/deltanet.c tokenization/bpe.c tokenization/unicode.c
CLI_HEADERS := checkpoint/reader.h checkpoint/json.h generation/generate.h models/common/decoder.h \
               models/llama/forward.h tokenization/bpe.h tokenization/unicode.h tokenization/unicode_data.h

.PHONY: lightformer
lightformer: $(BUILD)/lightformer
$(BUILD)/lightformer: $(CLI_SRC) $(CLI_HEADERS) $(HEADERS) $(BUILD)/liblightformer_cpu.a
	$(CC) $(CPPFLAGS) $(CFLAGS) $(INCLUDES) $(CLI_SRC) $(BUILD)/liblightformer_cpu.a -lm -o $@
