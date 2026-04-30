package main

/*
#cgo CFLAGS: -I/data/data/com.termux/files/home/bvm-ai-engine/llama.cpp/include -I/data/data/com.termux/files/home/bvm-ai-engine/llama.cpp/ggml/include
#cgo LDFLAGS: -L/data/data/com.termux/files/home/bvm-ai-engine/dist -lllama -lggml -lggml-base -lggml-cpu -lllama-common
#include "llama.h"
#include <stdlib.h>
#include <stdbool.h>
#include <stdint.h>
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
        C.llama_log_set(nil, nil)
	defer C.llama_backend_free()

	// 1. Load Model
	mparams := C.llama_model_default_params()
	modelPath := C.CString("./models/phi-3-mini.gguf")
	defer C.free(unsafe.Pointer(modelPath))
	model := C.llama_model_load_from_file(modelPath, mparams)
	if model == nil { return }
	defer C.llama_model_free(model)
	vocab := C.llama_model_get_vocab(model)

	// 2. Setup Context (2048 Tokens)
	cparams := C.llama_context_default_params()
	cparams.n_ctx = 2048 
	ctx := C.llama_init_from_model(model, cparams)
	if ctx == nil { return }
	defer C.llama_free(ctx)

	// 3. Alokasi Batch Secara Resmi (Agar Tidak Panic/Nil Pointer)
	// Kita alokasikan ruang untuk 512 token sekaligus
	batch := C.llama_batch_init(512, 0, 1)
	defer C.llama_batch_free(batch)

	n_past := C.int(0) 
	max_ctx := C.int(2048)

	scanner := bufio.NewScanner(os.Stdin)
	fmt.Println("\n=== BVM AI ENGINE V2.9 (SOLID-BATCH) ===")
	fmt.Println("Status: Memory Allocated | Mode: Stable Flow")

	for {
		fmt.Print("\nUser > ")
		if !scanner.Scan() { break }
		prompt := scanner.Text()
		if strings.ToLower(prompt) == "exit" { break }

		if n_past > (max_ctx - 400) {
			fmt.Println("\n[SYSTEM] Rotasi memori internal...")
			n_past = 0
		}

	formattedPrompt := fmt.Sprintf("<|im_start|>system\n" +
	    "Kamu adalah BVM AI, asisten cerdas untuk ekosistem BVM (BVM Virtual Machine). " +
	    "BVM-Core adalah protokol modular network yang dibangun di atas Bitcoin. " +
	    "Tugasmu adalah membantu Jenderal mengelola node, memantau hash, dan produksi blok. " +
	    "Bitcoin adalah lapisan dasar keamanan kita.<|im_end|>\n" +
	    "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n", prompt)

		n_tokens := C.int(len(formattedPrompt) + 64)
		if n_tokens > 512 { n_tokens = 512 } // Batasi agar tidak overload batch
		
		c_prompt := C.CString(formattedPrompt)
		n_tokens = C.llama_tokenize(vocab, c_prompt, C.int(len(formattedPrompt)), batch.token, n_tokens, true, true)
		C.free(unsafe.Pointer(c_prompt))

		batch.n_tokens = n_tokens
		for i := C.int(0); i < n_tokens; i++ {
			*(*C.llama_pos)(unsafe.Pointer(uintptr(unsafe.Pointer(batch.pos)) + uintptr(i)*unsafe.Sizeof(C.llama_pos(0)))) = C.llama_pos(n_past + i)
			*(*C.int)(unsafe.Pointer(uintptr(unsafe.Pointer(batch.n_seq_id)) + uintptr(i)*unsafe.Sizeof(C.int(0)))) = 1
			*(*C.llama_seq_id)(unsafe.Pointer(uintptr(unsafe.Pointer(*batch.seq_id)) + uintptr(i)*unsafe.Sizeof(C.llama_seq_id(0)))) = 0
			*(*C.int8_t)(unsafe.Pointer(uintptr(unsafe.Pointer(batch.logits)) + uintptr(i)*unsafe.Sizeof(C.int8_t(0)))) = 0
		}
		// Aktifkan logit hanya untuk token terakhir
		*(*C.int8_t)(unsafe.Pointer(uintptr(unsafe.Pointer(batch.logits)) + uintptr(n_tokens-1)*unsafe.Sizeof(C.int8_t(0)))) = 1

		if C.llama_decode(ctx, batch) != 0 { 
			n_past = 0
			continue 
		}
		n_past += n_tokens

		fmt.Print("AI   > ")
		for i := 0; i < 250; i++ {
			logits := C.llama_get_logits_ith(ctx, C.int(batch.n_tokens-1))
			id := C.llama_token(0)
			max_p := C.float(-1e10)
			for tid := C.llama_token(0); tid < C.llama_token(C.llama_vocab_n_tokens(vocab)); tid++ {
				p := *(*C.float)(unsafe.Pointer(uintptr(unsafe.Pointer(logits)) + uintptr(tid)*4))
				if p > max_p { max_p = p; id = tid }
			}

			if C.llama_vocab_is_eog(vocab, id) { break }

			buf := make([]byte, 128)
			n := C.llama_token_to_piece(vocab, id, (*C.char)(unsafe.Pointer(&buf[0])), 128, 0, true)
			fmt.Print(string(buf[:n]))

			// Siapkan batch untuk token tunggal berikutnya
			batch.n_tokens = 1
			*batch.token = id
			*(*C.llama_pos)(unsafe.Pointer(batch.pos)) = C.llama_pos(n_past)
			*(*C.int8_t)(unsafe.Pointer(batch.logits)) = 1

			if C.llama_decode(ctx, batch) != 0 { break }
			n_past++
		}
		fmt.Println()
	}
}
