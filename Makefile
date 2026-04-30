# Variabel Path
DIST_DIR := ./dist
MODEL_DIR := ./models
LLAMA_DIR := ./llama.cpp
MODEL_NAME := phi-3-mini.gguf

.PHONY: all setup build_llama download_model run clean

# Default: Menyiapkan semua dan menjalankan engine
all: setup run

# 1. Alur Setup Lengkap
setup: build_llama download_model

# 2. Membangun Otot (Library C++)
build_llama:
	@echo "=== Membangun Library Llama.cpp ==="
	@if [ ! -d "$(LLAMA_DIR)" ]; then \
		git clone https://github.com/ggerganov/llama.cpp.git; \
	fi
	mkdir -p $(LLAMA_DIR)/build
	cd $(LLAMA_DIR)/build && cmake .. -DBUILD_SHARED_LIBS=ON && cmake --build . --config Release
	mkdir -p $(DIST_DIR)
	cp $(LLAMA_DIR)/build/bin/*.so* $(DIST_DIR)/
	@echo "[SUCCESS] Library berhasil dibangun di $(DIST_DIR)"

# 3. Mendownload Otak (Model)
download_model:
	@echo "=== Mendownload Model Qwen (Alias: Phi-3) ==="
	mkdir -p $(MODEL_DIR)
	python3 -c "from huggingface_hub import hf_hub_download; hf_hub_download(repo_id='Qwen/Qwen2.5-1.5B-Instruct-GGUF', filename='qwen2.5-1.5b-instruct-q4_k_m.gguf', local_dir='$(MODEL_DIR)')"
	mv $(MODEL_DIR)/qwen2.5-1.5b-instruct-q4_k_m.gguf $(MODEL_DIR)/$(MODEL_NAME)
	@echo "[SUCCESS] Model siap di $(MODEL_DIR)/$(MODEL_NAME)"

# 4. Menjalankan Engine
run:
	@echo "=== Menjalankan BVM AI Engine ==="
	export LD_LIBRARY_PATH=$(PWD)/$(DIST_DIR):$$LD_LIBRARY_PATH && go run main.go

# 5. Pembersihan (Diet Penyimpanan)
clean:
	@echo "=== Membersihkan Cache Build (Diet Penyimpanan) ==="
	rm -rf $(LLAMA_DIR)/build
	@echo "[DONE] Penyimpanan telah dibersihkan."
