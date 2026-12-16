// llama-nll: mean per-token NLL for short text (segment-level scoring).
// Matches the torch detector convention: avg over all predicted tokens,
// no half-window truncation. qwen2 has no BOS; vocab decides add_special.
#include "llama.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <string>
#include <vector>
#include <fstream>
#include <sstream>
#include <algorithm>

static void die(const char * msg) { fprintf(stderr, "llama-nll: %s\n", msg); exit(1); }

static std::string read_all(const char * path) {
    std::ifstream f(path, std::ios::binary);
    if (!f) die("cannot open input file");
    std::ostringstream ss; ss << f.rdbuf();
    return ss.str();
}

int main(int argc, char ** argv) {
    const char * model_path = nullptr;
    const char * file_path  = nullptr;
    std::string text;
    int n_ctx_req = 2048;
    int ngl = 0;
    int n_threads = 2;
    int n_batch = 256;

    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() -> const char * { if (i + 1 >= argc) die("missing arg value"); return argv[++i]; };
        if (a == "-m") model_path = next();
        else if (a == "-f") file_path = next();
        else if (a == "--text") text = next();
        else if (a == "-c") n_ctx_req = atoi(next());
        else if (a == "-ngl") ngl = atoi(next());
        else if (a == "-t") n_threads = atoi(next());
        else if (a == "-b") n_batch = atoi(next());
        else if (a == "-h" || a == "--help") { printf("usage: llama-nll -m model.gguf (-f file | --text str) [-c 2048] [-ngl 0] [-t 2] [-b 256]\n"); return 0; }
        else die("unknown arg");
    }
    if (!model_path) die("-m required");
    if (file_path) text = read_all(file_path);
    if (text.empty()) die("empty input");

    llama_backend_init();

    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = ngl;
    llama_model * model = llama_model_load_from_file(model_path, mp);
    if (!model) die("model load failed");
    const llama_vocab * vocab = llama_model_get_vocab(model);

    llama_context_params cp = llama_context_default_params();
    cp.n_ctx   = n_ctx_req;
    cp.n_batch = n_batch;
    cp.n_ubatch = n_batch;
    cp.no_perf = true;
    llama_context * ctx = llama_init_from_model(model, cp);
    if (!ctx) die("context init failed");
    llama_set_n_threads(ctx, n_threads, n_threads);

    const int n_vocab = llama_vocab_n_tokens(vocab);
    const bool add_special = llama_vocab_get_add_bos(vocab) || llama_vocab_get_add_eos(vocab);

    int n_tok = -llama_tokenize(vocab, text.c_str(), (int32_t)text.size(), nullptr, 0, add_special, true);
    if (n_tok < 2) die("text too short after tokenization");
    std::vector<llama_token> tokens(n_tok);
    if (llama_tokenize(vocab, text.c_str(), (int32_t)text.size(), tokens.data(), n_tok, add_special, true) < 0)
        die("tokenize failed");

    double sum = 0.0;
    long   count = 0;
    std::vector<float> row(n_vocab);

    size_t pos = 0;
    while (pos + 1 < (size_t)n_tok) {
        int n_avail = (int)((size_t)n_tok - pos);
        int n_win = std::min(n_avail, (int)cp.n_ctx);
        llama_batch_ext * b = llama_batch_ext_init(ctx);
        for (int t = 0; t < n_win; t++)
            llama_batch_ext_add_token(b, 0, tokens[pos + t]);
        // logits at every predecessor position; last token's next is unknown
        for (int t = 0; t < n_win - 1; t++)
            llama_batch_ext_set_output_logits(b, t, true);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b)) die("decode failed");
        llama_batch_ext_free(b);
        // predict tokens[pos+1 .. pos+n_win-1] from logits at their predecessors
        for (int t = 1; t < n_win; t++) {
            const float * lg = llama_get_logits_ith(ctx, t - 1);
            float mx = -INFINITY;
            for (int v = 0; v < n_vocab; v++) mx = std::max(mx, lg[v]);
            double lse = 0.0;
            for (int v = 0; v < n_vocab; v++) lse += expf(lg[v] - mx);
            lse = mx + log(lse);
            sum += lse - (double)lg[tokens[pos + t]];
            count++;
        }
        llama_memory_clear(llama_get_memory(ctx), false);
        pos += (size_t)(n_win - 1);
    }

    double mean = count ? sum / count : 0.0;
    printf("{\"n_tokens\": %d, \"mean_nll\": %.4f}\n", n_tok, mean);

    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
