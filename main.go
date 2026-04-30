package main

/*
#cgo CFLAGS: -I/data/data/com.termux/files/home/bvm-ai-engine/llama.cpp/include -I/data/data/com.termux/files/home/bvm-ai-engine/llama.cpp/ggml/include
#cgo LDFLAGS: -L/data/data/com.termux/files/home/bvm-ai-engine/dist -lllama -lggml -lggml-base -lggml-cpu -lllama-common
#include "llama.h"
#include <stdlib.h>
#include <string.h>
*/
import "C"
import (
	"bufio"
	"fmt"
	"os"
	"strings"
	"unsafe"
)

func main() {
	C.llama_backend_init()
	defer C.llama_backend_free()

	// 1. Load Model (Gunakan fungsi terbaru llama_model_load_from_file)
	mparams := C.llama_model_default_params()
	modelPath := C.CString("./models/phi-3-mini.gguf")
	defer C.free(unsafe.Pointer(modelPath))
	model := C.llama_model_load_from_file(modelPath, mparams)
	if model == nil {
		fmt.Println("Gagal muat model!")
		return
	}
	defer C.llama_model_free(model)

	// Ambil Vocab (PENTING: Ini perbaikan untuk error Jenderal tadi)
	vocab := C.llama_model_get_vocab(model)

	// 2. Setup Context
	cparams := C.llama_context_default_params()
	cparams.n_ctx = 512
	ctx := C.llama_init_from_model(model, cparams)
	if ctx == nil {
		fmt.Println("Gagal buat context!")
		return
	}
	defer C.llama_free(ctx)

	scanner := bufio.NewScanner(os.Stdin)
	fmt.Println("\n=== BVM AI ENGINE ONLINE (QWEN) ===")
	fmt.Println("Silakan ketik pesan Jenderal (Ketik 'exit' untuk keluar):")

	for {
		fmt.Print("\nUser > ")
		if !scanner.Scan() { break }
		prompt := scanner.Text()
		if strings.ToLower(prompt) == "exit" { break }

		// Format pesan agar Qwen mengerti (Chat ML Template)
		systemPrompt := "Kamu adalah BVM AI, asisten pintar yang dikembangkan oleh Jenderal dalam proyek BVM AI Engine. Jawablah dengan singkat, tegas, dan cerdas."

		// Format ChatML yang lebih lengkap
		formattedPrompt := fmt.Sprintf("<|im_start|>system\n%s<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n", systemPrompt, prompt)

		// Tokenisasi menggunakan prompt yang sudah diformat
		n_tokens := C.int(len(formattedPrompt) + 16)
		tokens := make([]C.llama_token, n_tokens)
		c_prompt := C.CString(formattedPrompt)
		n_tokens = C.llama_tokenize(vocab, c_prompt, C.int(len(formattedPrompt)), &tokens[0], n_tokens, true, true)
		C.free(unsafe.Pointer(c_prompt))

		fmt.Print("AI   > ")
		
		batch := C.llama_batch_get_one(&tokens[0], n_tokens)
		if C.llama_decode(ctx, batch) != 0 { continue }

		for i := 0; i < 100; i++ {
			logits := C.llama_get_logits_ith(ctx, C.int(batch.n_tokens-1))
			n_vocab := C.llama_vocab_n_tokens(vocab)
			
			id := C.llama_token(0)
			max_p := C.float(-1e10)
			for tid := C.llama_token(0); tid < C.llama_token(n_vocab); tid++ {
				p := *(*C.float)(unsafe.Pointer(uintptr(unsafe.Pointer(logits)) + uintptr(tid)*4))
				if p > max_p { max_p = p; id = tid }
			}

			if C.llama_vocab_is_eog(vocab, id) { break }

			buf := make([]byte, 128)
			n := C.llama_token_to_piece(vocab, id, (*C.char)(unsafe.Pointer(&buf[0])), 128, 0, true)
			fmt.Print(string(buf[:n]))

			batch = C.llama_batch_get_one(&id, 1)
			if C.llama_decode(ctx, batch) != 0 { break }
		}
		fmt.Println()
	}
}
