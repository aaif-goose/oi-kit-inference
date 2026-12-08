// Teacher-forced prediction-head (MTP) and target score rows through llama.cpp's
// own draft-mtp driver (common/speculative.cpp), derived from
// examples/speculative-simple at the same revision.
//
//   qwen4_prediction_reference PROMPT_IDS FORCED_IDS OUT <llama.cpp args>
//
// <llama.cpp args> are speculative-simple's, e.g.
//   -m TARGET.gguf -md HEAD.gguf --spec-type draft-mtp --spec-draft-n-max 1
//   --spec-draft-n-min 0 --spec-draft-p-min 0 --spec-draft-sampling greedy
//   -c 512 -t 8 -ctk f32 -ctv f32 -fa off -ngl 0 -ngld 0
//
// The prompt minus its last token is prefilled; then for r = 0..len(FORCED):
// the head drafts one token from (last token, target state of the position
// before), giving the head row that predicts generated token r; the target
// evaluates the last token alone (no draft is verified), giving the target row
// that predicts generated token r; the speculative driver catches up; the next
// forced token becomes the last token. So every round sees exactly the context
// of a teacher-forced decode along PROMPT + FORCED, as one round of
// speculative-simple whose draft is rejected.
//
// OUT holds, per round, the lines "draft r 1 V" and "target r 1 V", each
// followed by V little-endian F32 values.
#include "arg.h"
#include "common.h"
#include "sampling.h"
#include "speculative.h"
#include "log.h"
#include "llama.h"

#include <algorithm>
#include <clocale>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

static std::vector<llama_token> parse_ids(const char * text) {
    std::vector<llama_token> ids;
    std::stringstream input(text);
    std::string word;
    while (std::getline(input, word, ',')) {
        ids.push_back((llama_token) std::stol(word));
    }
    return ids;
}

int main(int argc, char ** argv) {
    std::setlocale(LC_NUMERIC, "C");
    if (argc < 4) {
        fprintf(stderr, "usage: %s PROMPT_IDS FORCED_IDS OUT <llama.cpp args>\n", argv[0]);
        return 2;
    }
    const auto inp = parse_ids(argv[1]);
    const auto forced = parse_ids(argv[2]);
    const std::string out_path = argv[3];
    std::vector<char *> rest{argv[0]};
    for (int i = 4; i < argc; ++i) rest.push_back(argv[i]);

    common_params params;
    common_init();
    if (!common_params_parse((int) rest.size(), rest.data(), params, LLAMA_EXAMPLE_SPECULATIVE)) {
        return 1;
    }
    // Draft sampling on the backend keeps only the top candidates of a row.
    params.speculative.draft.backend_sampling = false;
    const auto output_limits = common_speculative_get_output_limits(
            params.n_batch, params.n_parallel, common_speculative_n_max(&params.speculative));
    params.n_outputs_max = output_limits.total;
    params.n_outputs_max_per_seq = output_limits.per_seq;

    llama_backend_init();
    llama_numa_init(params.numa);
    auto llama_init_tgt = common_init_from_params(params);
    llama_model * model_tgt = llama_init_tgt->model();
    llama_context * ctx_tgt = llama_init_tgt->context();
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model_tgt));

    common_speculative_init_result_ptr spec_init;
    {
        common_params params_dft = common_base_params_to_speculative(params);
        spec_init = common_speculative_init_from_params(params_dft, model_tgt, ctx_tgt);
        params.speculative.draft.ctx_tgt = ctx_tgt;
        params.speculative.draft.ctx_dft = spec_init->context();
    }
    llama_context * ctx_dft = params.speculative.draft.ctx_dft;
    if (ctx_dft == nullptr) {
        LOG_ERR("no draft context\n");
        return 1;
    }
    const bool use_ckpt_dft = common_context_can_seq_rm(ctx_dft) == COMMON_CONTEXT_SEQ_RM_TYPE_FULL;
    if (inp.size() < 2 || inp.size() > llama_n_batch(ctx_tgt)) {
        LOG_ERR("prompt must have 2..n_batch tokens\n");
        return 1;
    }

    const llama_seq_id seq_id = 0;
    struct common_speculative * spec = common_speculative_init(params.speculative, 1);
    if (spec == nullptr) {
        LOG_ERR("failed to initialize speculative decoding\n");
        return 1;
    }
    {
        common_batch batch_prompt(ctx_tgt);
        for (size_t i = 0; i < inp.size() - 1; ++i) {
            batch_prompt.add(inp[i], i, seq_id, false);
        }
        llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_prompt.get());
        if (!common_speculative_process(spec, batch_prompt)) {
            LOG_ERR("failed to process speculative prompt\n");
            return 1;
        }
    }
    llama_token id_last = inp.back();
    llama_tokens prompt_tgt(inp.begin(), inp.end() - 1);
    int n_past = (int) inp.size() - 1;
    common_speculative_begin(spec, seq_id, prompt_tgt);
    common_batch batch_tgt(ctx_tgt);
    llama_tokens draft;
    common_prompt_checkpoint ckpt;

    std::ofstream out(out_path, std::ios::binary | std::ios::trunc);
    const auto write_row = [&](const char * role, size_t round, const float * row) {
        out << role << ' ' << round << " 1 " << n_vocab << '\n';
        out.write(reinterpret_cast<const char *>(row), (std::streamsize) n_vocab * sizeof(float));
    };
    std::vector<llama_token> draft_ids, target_ids;
    for (size_t round = 0; round <= forced.size(); ++round) {
        ckpt.update_pos(prompt_tgt.size(),
                llama_memory_seq_pos_min(llama_get_memory(ctx_tgt), seq_id),
                llama_memory_seq_pos_max(llama_get_memory(ctx_tgt), seq_id));
        if (use_ckpt_dft) {
            ckpt.update_dft(ctx_dft, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY);
        }
        draft.clear();
        common_speculative_get_draft_params(spec, seq_id) = {
            /* .drafting   = */ true,
            /* .n_max      = */ 1,
            /* .pos0       = */ n_past,
            /* .id_last    = */ id_last,
            /* .prompt     = */ &prompt_tgt,
            /* .result     = */ &draft,
        };
        common_speculative_draft(spec);
        const float * head = llama_get_logits_ith(ctx_dft, -1);
        if (draft.size() != 1 || head == nullptr) {
            LOG_ERR("round %zu: the head did not draft one token\n", round);
            return 1;
        }
        write_row("draft", round, head);
        draft_ids.push_back(draft[0]);
        if (use_ckpt_dft) {
            GGML_ASSERT(ckpt.load_dft(ctx_dft, seq_id, LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY));
        }
        llama_memory_seq_rm(llama_get_memory(ctx_dft), seq_id, ckpt.pos_max + 1, -1);

        batch_tgt.clear();
        batch_tgt.add(id_last, n_past, seq_id, true);
        llama_process(ctx_tgt, LLAMA_PROCESS_TYPE_DECODE, batch_tgt.get());
        const float * target = llama_get_logits_ith(ctx_tgt, -1);
        write_row("target", round, target);
        target_ids.push_back((llama_token) (std::max_element(target, target + n_vocab) - target));
        if (!common_speculative_process(spec, batch_tgt)) {
            LOG_ERR("failed to process speculative batch\n");
            return 1;
        }
        common_speculative_accept(spec, seq_id, 0);
        if (round == forced.size()) {
            break;
        }
        prompt_tgt.push_back(id_last);
        id_last = forced[round];
        ++n_past;
    }
    out.close();
    const auto print = [](const char * name, const std::vector<llama_token> & ids) {
        printf("%s=", name);
        for (size_t i = 0; i < ids.size(); ++i) printf(i ? ",%d" : "%d", ids[i]);
        printf("\n");
    };
    print("head_argmax", draft_ids);
    print("target_argmax", target_ids);
    common_speculative_free(spec);
    llama_backend_free();
    return 0;
}
