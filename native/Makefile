CC ?= cc
NVCC ?= nvcc
HIPCC ?= hipcc
CFLAGS ?= -O2 -Wall -Wextra -std=c11
NVCCFLAGS ?= -O2
HIPFLAGS ?= -O2
BUILD := build
SRC := src/transformers
INCLUDES := -Iinclude -I$(SRC)
HEADERS := include/lightformer.h $(SRC)/ops/rmsnorm_internal.h $(SRC)/ops/rmsnorm_values.h $(SRC)/ops/tensor_values.h
GPU_HEADERS := $(HEADERS) $(SRC)/backends/shared/rmsnorm_kernel.h

.PHONY: c cpu cuda hip rocm test test-cuda test-rocm
c cpu: $(BUILD)/liblightformer_cpu.a
cuda: $(BUILD)/liblightformer_cuda.a
hip rocm: $(BUILD)/liblightformer_hip.a

$(BUILD):
	mkdir -p $@

$(BUILD)/cpu.o: $(SRC)/backends/c/rmsnorm.c $(HEADERS) | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(INCLUDES) -c $< -o $@

$(BUILD)/cuda.o: $(SRC)/backends/cuda/rmsnorm.cu $(GPU_HEADERS) | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $(INCLUDES) -c $< -o $@

$(BUILD)/hip.o: $(SRC)/backends/hip/rmsnorm.hip $(GPU_HEADERS) | $(BUILD)
	$(HIPCC) $(HIPFLAGS) $(INCLUDES) -c $< -o $@

$(BUILD)/model_format.o: $(SRC)/ops/rmsnorm_format.c include/lightformer.h | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(INCLUDES) -fPIC -c $< -o $@

$(BUILD)/linear.o: $(SRC)/backends/c/linear.c $(HEADERS) | $(BUILD)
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
$(BUILD)/liblightformer_cpu.so: $(SRC)/backends/c/rmsnorm.c $(HEADERS) $(BUILD)/linear.o $(BUILD)/model_format.o | $(BUILD)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(INCLUDES) -fPIC -shared $< $(BUILD)/linear.o $(BUILD)/model_format.o -lm -o $@

$(BUILD)/liblightformer_cuda.so: $(SRC)/backends/cuda/rmsnorm.cu $(GPU_HEADERS) $(BUILD)/model_format.o | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $(INCLUDES) -Xcompiler=-fPIC -shared $< $(BUILD)/model_format.o -o $@

$(BUILD)/liblightformer_hip.so: $(SRC)/backends/hip/rmsnorm.hip $(GPU_HEADERS) $(BUILD)/model_format.o | $(BUILD)
	$(HIPCC) $(HIPFLAGS) $(INCLUDES) -fPIC -shared $< $(BUILD)/model_format.o -o $@

CLI_SRC := $(SRC)/backends/c/decoder_ops.c $(SRC)/backends/c/attention.c $(SRC)/backends/c/gated_delta.c \
           $(SRC)/configuration_utils.c $(SRC)/ops/ops.c \
           $(SRC)/cli/main.c $(SRC)/utils/json.c $(SRC)/core_model_loading.c \
           $(SRC)/generation/utils.c $(SRC)/modeling_utils.c $(SRC)/modeling_layers.c \
           $(SRC)/models/llama/modeling_llama.c $(SRC)/models/qwen2/modeling_qwen2.c $(SRC)/models/qwen3/modeling_qwen3.c \
           $(SRC)/models/qwen3_5/modeling_qwen3_5.c $(SRC)/tokenization_bpe.c $(SRC)/utils/unicode/unicode.c
CLI_HEADERS := $(SRC)/configuration_utils.h $(SRC)/ops/ops.h \
              $(SRC)/core_model_loading.h $(SRC)/utils/json.h $(SRC)/generation/utils.h $(SRC)/modeling_utils.h \
               $(SRC)/models/llama/modeling_llama.h $(SRC)/tokenization_bpe.h $(SRC)/utils/unicode/unicode.h $(SRC)/utils/unicode/unicode_data.h

.PHONY: lightformer
lightformer: $(BUILD)/lightformer
$(BUILD)/lightformer: $(CLI_SRC) $(CLI_HEADERS) $(HEADERS) $(BUILD)/liblightformer_cpu.a
	$(CC) $(CPPFLAGS) $(CFLAGS) $(INCLUDES) $(CLI_SRC) $(BUILD)/liblightformer_cpu.a -lm -o $@

# Link the same model and generation code against one tensor backend.
GPU_CLI_SRC := $(filter-out $(SRC)/backends/c/%.c $(SRC)/ops/ops.c,$(CLI_SRC))
$(BUILD)/gpu-cli/%.o: %.c $(CLI_HEADERS) $(HEADERS)
	mkdir -p $(dir $@)
	$(CC) $(CPPFLAGS) $(CFLAGS) $(INCLUDES) -c $< -o $@

GPU_CLI_OBJ := $(patsubst %.c,$(BUILD)/gpu-cli/%.o,$(GPU_CLI_SRC))
.PHONY: lightformer-cuda lightformer-hip
lightformer-cuda: $(BUILD)/lightformer-cuda
lightformer-hip: $(BUILD)/lightformer-hip
$(BUILD)/decoder_cuda.o: $(SRC)/backends/cuda/decoder.cu include/lightformer.h $(SRC)/backends/shared/decoder_gpu.h $(SRC)/ops/ops.h | $(BUILD)
	$(NVCC) $(NVCCFLAGS) $(INCLUDES) -x cu -c $< -o $@
$(BUILD)/decoder_hip.o: $(SRC)/backends/hip/decoder.hip include/lightformer.h $(SRC)/backends/shared/decoder_gpu.h $(SRC)/ops/ops.h | $(BUILD)
	$(HIPCC) $(HIPFLAGS) $(INCLUDES) -x hip -c $< -o $@
$(BUILD)/lightformer-cuda: $(GPU_CLI_OBJ) $(BUILD)/decoder_cuda.o $(BUILD)/cuda.o $(BUILD)/liblightformer_cpu.a
	$(NVCC) $(NVCCFLAGS) $^ -o $@
$(BUILD)/lightformer-hip: $(GPU_CLI_OBJ) $(BUILD)/decoder_hip.o $(BUILD)/hip.o $(BUILD)/liblightformer_cpu.a
	$(HIPCC) $(HIPFLAGS) $^ -o $@
