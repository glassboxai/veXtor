# Cell 6 (MODIFIED WITH LOGS): RAG Decoder with Full Trace and Tensor Fix

def logical_beam_search_decoder_rag_debug(
    context: str,
    query: str,
    model,
    tokenizer,
    beam_width: int = 3,
    max_new_tokens: int = 30,
    alpha_start: float = 0.9,
    alpha_end: float = 0.2
):
    print("="*80)
    print("🚀 STARTING VEXTOR RAG DECODER (DEBUG MODE) 🚀")
    print("="*80)

    # 1. Intent Analysis
    initial_graph = enhanced_text_to_graph(query)
    target_graph = transform_query_graph_v2(initial_graph)
    target_embedding = graph_to_embedding(target_graph)

    print(f"🎯 Target Graph (Intent): {format_graph_as_string(target_graph)}")
    print(f"📊 Target Vector (Norm): {np.linalg.norm(target_embedding):.4f}\n")

    # 2. Prompt Construction
    rag_prompt = (
        "Instructions: Read the following text and answer the question using only the information provided.\n\n"
        f"Text: {context}\n\n"
        f"Question: {query}\n"
        "Answer:"
    )

    prompt_ids = tokenizer.encode(rag_prompt, return_tensors='pt').to(device)

    # Initialization
    # (Sequence, Accumulated Score)
    beams = [(torch.tensor([[]], dtype=torch.long, device=device), 0.0)]

    # Stop tokens: Period, question mark, exclamation, EOS, and NEWLINE
    stop_tokens_ids = {
        tokenizer.eos_token_id,
        tokenizer.encode('\n')[0],
        tokenizer.encode('.')[0],
        tokenizer.encode('!')[0]
    }

    # Reverse mapping for logs
    stop_tokens_map = {
        tokenizer.eos_token_id: "[EOS]",
        tokenizer.encode('\n')[0]: "[\\n]",
        tokenizer.encode('.')[0]: ".",
        tokenizer.encode('!')[0]: "!"
    }

    for step in range(max_new_tokens):
        progress = step / (max_new_tokens - 1) if max_new_tokens > 1 else 1
        current_alpha = alpha_start - (alpha_start - alpha_end) * progress

        print(f"\n🔸 STEP {step + 1} | Alpha (LLM Confidence): {current_alpha:.2f} | Logic: {1-current_alpha:.2f}")
        print("-" * 60)

        all_candidates = []

        # Iterate over each living "beam"
        for beam_idx, (generated_seq, score) in enumerate(beams):
            current_text = tokenizer.decode(generated_seq[0], skip_special_tokens=True)

            # Stop check
            if generated_seq.shape[1] > 0:
                last_token_id = generated_seq[0, -1].item()
                if last_token_id in stop_tokens_ids:
                    # If already finished, keep it as is
                    print(f"  🛑 Beam {beam_idx} FINISHED: '{current_text}' (Token: {stop_tokens_map.get(last_token_id, last_token_id)})")
                    all_candidates.append((generated_seq, score))
                    continue

            print(f"  🔦 Expanding Beam {beam_idx}: '{current_text}' (Score: {score:.4f})")

            # Inference
            input_ids = torch.cat([prompt_ids, generated_seq], dim=1)
            with torch.no_grad():
                outputs = model(input_ids)
                logits = outputs.logits[:, -1, :]

            # LLM Top K
            k_to_check = beam_width * 3 # Check more options to see what is happening
            log_probs = torch.nn.functional.log_softmax(logits, dim=-1)
            top_log_probs, top_indices = torch.topk(log_probs, k_to_check, dim=-1)

            valid_candidates_in_beam = 0

            for i in range(k_to_check):
                if valid_candidates_in_beam >= beam_width: break # Take only necessary ones after filtering

                token_id = top_indices[0, i].item()
                llm_score = top_log_probs[0, i].item()
                decoded_token = tokenizer.decode([token_id])

                # Raw token log
                token_repr = decoded_token.replace('\n', '\\n')

                print(f"    👉 Option {i+1}: '{token_repr}' (LogProb: {llm_score:.4f})", end="")

                # Start filter (Only at step 0)
                if step == 0:
                    clean_token = decoded_token.strip().lower()
                    if clean_token in FORBIDDEN_START_WORDS:
                        print(f" ❌ FILTERED (Forbidden word)")
                        continue
                    if not clean_token and token_repr.strip() == "":
                         print(f" ❌ FILTERED (Empty space)")
                         continue

                # Simulation
                hypothetical_generated_seq = torch.cat([generated_seq, top_indices[0, i].reshape(1, 1)], dim=1)
                hypothetical_text = tokenizer.decode(hypothetical_generated_seq[0], skip_special_tokens=True)

                # Graph Extraction
                hypothetical_graph = enhanced_text_to_graph(hypothetical_text)
                graph_str = format_graph_as_string(hypothetical_graph)

                # Embedding and Similarity
                hypothetical_embedding = graph_to_embedding(hypothetical_graph)
                logical_score = calculate_similarity(hypothetical_embedding, target_embedding)

                # Final Score
                new_score = score + (current_alpha * llm_score + (1 - current_alpha) * logical_score)

                print(f" ✅ ACCEPTED | Graph: {graph_str} | Score: {new_score:.4f}")

                all_candidates.append((hypothetical_generated_seq, new_score))
                valid_candidates_in_beam += 1

        # Selection of the best
        print("-" * 60)
        ordered_candidates = sorted(all_candidates, key=lambda x: x[1], reverse=True)
        beams = ordered_candidates[:beam_width]

        print(f"🏆 WINNERS OF STEP {step + 1}:")
        all_finished = True
        for idx, (seq, sc) in enumerate(beams):
            txt = tokenizer.decode(seq[0], skip_special_tokens=True)
            print(f"  #{idx+1}: '{txt}' (Score: {sc:.4f})")

            # Check if this beam has finished
            if seq.shape[1] > 0:
                last_id = seq[0, -1].item()
                if last_id not in stop_tokens_ids:
                    all_finished = False

        if all_finished:
            print("\n🏁 ALL BEAMS HAVE FINISHED.")
            break

    # --- FIX HERE ---
    # beams[0][0] is a tensor of shape [1, N].
    # We need [0] to get [N] (1 dimension) for the decoder.
    best_generated_seq = beams[0][0][0]

    result_text = tokenizer.decode(best_generated_seq, skip_special_tokens=True)
    return result_text