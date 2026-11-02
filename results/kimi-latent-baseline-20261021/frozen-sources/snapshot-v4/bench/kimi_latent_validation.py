#!/usr/bin/env python3
"""Real-weight decode comparison and explicitly full-scan top-k quality pilot.

No official benchmark or 1M task-quality claim. Prefill is identical for all
policies; snapshots reset KDA states and MLA prefix lengths before each decode.
"""
import argparse
import copy
import gc
import hashlib
import json
from pathlib import Path
import random
import re
import sys
import time
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import torch
from transformers import AutoTokenizer, KimiLinearForCausalLM
from transformers.cache_utils import DynamicCache
from bench.kimi_capacity_probe import MODEL_ID, REVISION, emit, memory, kernel_preflight, decode_timing_report
from kvoffload.kimi_capacity import KimiCapacityOffload, CpuLatents, exact_mla_attention, install_fla_kda
from kvoffload.kimi_latent import absorbed_decode


def sample_prompt(tok, corpus, length, task, seed, max_new=256):
    rng = random.Random(seed)
    answer = str(rng.randrange(1000000, 9999999))
    key = 'KEY_' + str(seed)
    if task == 'needle':
        facts = [f'\nThe access code for {key} is {answer}.\n']
        question = f'What is the access code for {key}? Output only its seven digits.'
    else:
        name = 'PERSON_' + str(seed)
        facts = [f'\nThe person assigned to {key} is {name}.\n',
                 f'\nThe access code assigned to {name} is {answer}.\n']
        question = f'Find the person assigned to {key}, then their access code. Output only its seven digits.'
    # Deterministic disjoint facts at multiple depths. These are synthetic pilot
    # tasks, not official RULER samples, and answer text never enters selection.
    parts = []
    available = max(32, length - 512)
    positions = [.1, .5, .9] if task == 'needle' else [.2, .8]
    fact_positions = [positions[seed % 3]] if task == 'needle' else positions
    previous = 0
    for fraction, fact in zip(fact_positions, facts):
        end = int(available * fraction)
        parts.append(tok.decode(corpus[previous:end], skip_special_tokens=True))
        parts.append(fact)
        previous = end
    parts.append(tok.decode(corpus[previous:available], skip_special_tokens=True))
    message = 'Read the following text and answer the final question.\n' + ''.join(parts) + '\n' + question
    ids = tok.apply_chat_template([{'role':'user', 'content':message}],
                                 tokenize=True, add_generation_prompt=True,
                                 return_tensors='pt', return_dict=True)['input_ids']
    if ids.shape[1] + max_new > length or ids.shape[1] < length * .8:
        raise ValueError(f'Pilot prompt budget invalid: {ids.shape[1]} vs {length}')
    return ids, answer


@torch.inference_mode()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--model-dir', type=Path, required=True)
    ap.add_argument('--text', type=Path, required=True)
    ap.add_argument('--output', type=Path, required=True)
    ap.add_argument('--lengths', default='4096,32768')
    ap.add_argument('--samples', type=int, default=3)
    ap.add_argument('--max-new', type=int, default=256)
    ap.add_argument('--quality-only', action='store_true', help='Keep real-layer checks; skip paired performance loop')
    args = ap.parse_args()
    if not 1 <= args.max_new <= 256:
        raise ValueError('Quality output budget must be 1..256 tokens')
    if args.output.exists():
        raise ValueError('Fresh output required')
    args.output.parent.mkdir(parents=True, exist_ok=True)
    lengths = [int(x) for x in args.lengths.split(',')]
    if max(lengths) > 32768 or min(lengths) < 1024:
        raise ValueError('This oracle pilot supports 1K..32K')
    manifest = json.loads((args.model_dir/'capacity_snapshot.json').read_text())
    assert manifest['repo_id'] == MODEL_ID and manifest['revision'] == REVISION
    for filename, digest in manifest['metadata_sha256'].items():
        assert hashlib.sha256((args.model_dir/filename).read_bytes()).hexdigest() == digest
    torch.set_num_threads(12)
    torch.manual_seed(17)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.enable_flash_sdp(False)
    torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False)
    torch.backends.cuda.enable_math_sdp(True)
    assert torch.cuda.device_count() == 1
    emit(args.output, 'kernel_preflight', **kernel_preflight())
    install_fla_kda()
    KimiLinearForCausalLM._keep_in_fp32_modules_strict = ['A_log', 'dt_bias']
    model, info = KimiLinearForCausalLM.from_pretrained(
        args.model_dir, dtype=torch.bfloat16, device_map={'':'cpu'},
        attn_implementation='sdpa', output_loading_info=True)
    assert not any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs'))
    model = model.eval().to('cuda:0')
    assert all(p.is_cuda and p.dtype == (torch.float32 if n.endswith(('A_log','dt_bias'))
                                       else torch.bfloat16) for n,p in model.named_parameters())
    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True)
    text = args.text.read_text()
    corpus = tok.encode(text, add_special_tokens=False)
    if len(corpus) < max(lengths):
        corpus = (corpus * (max(lengths)//len(corpus)+1))[:max(lengths)]
    emit(args.output, 'loaded', model=MODEL_ID, revision=REVISION, memory=memory(torch.device('cuda:0')),
         limitations='Synthetic retrieval pilot, not official RULER or 1M quality. Oracle selection scans all history; oracle wall time is not deployable TPS.')

    # Identical real-layer inputs isolate algebraic/BF16 errors from downstream
    # MoE routing. Check every MLA module and causal one-token decode position.
    captured = {}
    handles = []
    for idx, layer in enumerate(model.model.layers):
        if model.config.layer_types[idx] == 'full_attention':
            def hook(m, inputs, kwargs, output, idx=idx):
                captured[idx] = (kwargs.get('hidden_states', inputs[0] if inputs else None).detach(), output[0].detach())
            handles.append(layer.self_attn.register_forward_hook(hook, with_kwargs=True))
    ids = torch.tensor(corpus[:129], device='cuda:0')[None]
    model(ids, use_cache=False, logits_to_keep=1)
    for handle in handles: handle.remove()
    for idx,(hidden, expected) in captured.items():
        m = model.model.layers[idx].self_attn
        c, s = m.kv_a_proj_with_mqa(hidden).split([m.kv_lora_rank,m.qk_rope_head_dim], -1)
        c = m.kv_a_layernorm(c)
        store = CpuLatents(129, m.kv_lora_rank, m.qk_rope_head_dim, c.dtype, pin_memory=True)
        store.append(c[None], s[None])
        q = m.q_proj(hidden[:,-1:]).view(1,1,m.num_heads,m.qk_head_dim).transpose(1,2)
        actual = m.o_proj(absorbed_decode(m,q,store,key_tile=31)).float()
        reference = expected[:,-1:].float()
        rel = float((actual-reference).norm()/reference.norm().clamp_min(1e-12))
        emit(args.output,'absorbed_component',layer=idx,relative_l2=rel,max_abs=float((actual-reference).abs().max()))
        if rel > .015 or not torch.isfinite(actual).all():
            raise RuntimeError(f'Absorbed BF16 component gate failed at {idx}: {rel}')
    del captured, hidden, expected, ids, actual, reference, store, c, s, q
    gc.collect(); torch.cuda.empty_cache()

    adapter = KimiCapacityOffload(model,max(lengths),query_tile=512,key_tile=4096,
                                  decode_backend='absorbed')
    def forward(ids, cache, start):
        return model(ids.to('cuda:0'),past_key_values=cache,use_cache=True,logits_to_keep=1,
                     position_ids=torch.arange(start,start+ids.shape[1],device='cuda:0')[None],
                     attention_mask={'full_attention':None,'linear_attention':None}).logits

    # Real corpus prefixes, identical tokens and KDA snapshot for both paths.
    # Measure fixed token forwards (teacher-forced) to avoid route divergence.
    for length in ([] if args.quality_only else lengths):
        adapter.clear()
        adapter.key_tile = 4096
        cache = DynamicCache(config=model.config)
        prefix = length - 80
        for start in range(0,prefix,512):
            logits = forward(torch.tensor(corpus[start:min(start+512,prefix)])[None],cache,start)
        saved = copy.deepcopy(cache)
        for backend in ('expanded','absorbed'):
            adapter.decode_backend = backend
            adapter.decode_key_tile = 32768
            adapter.history_fraction = 1
            cache = copy.deepcopy(saved)
            for st in adapter.stores.values(): st.length = prefix
            latencies=[]; outputs=[]
            for step in range(80):
                token = torch.tensor([[corpus[prefix+step]]])
                torch.cuda.synchronize(); begun=time.perf_counter()
                logits = forward(token,cache,prefix+step)
                torch.cuda.synchronize(); duration=time.perf_counter()-begun
                if step>=16:
                    latencies.append(duration); outputs.append(logits.float().cpu())
            report=decode_timing_report(latencies,sum(latencies),prefix+16,length,16)
            report.update(sampling='teacher_forced_identical_corpus_tokens',
                          includes=['model forward', 'CPU/GPU KV transfers', 'CUDA completion synchronization'],
                          excludes=['checkpoint loading', 'prefill', 'warmup tokens', 'token selection',
                                    'per-step logits copy to CPU', 'log writes'],
                          scope='Synchronized teacher-forced forward timing; not end-to-end generation TPS')
            emit(args.output,'baseline_decode',backend=backend,total_tokens=length,
                 input_sha256=hashlib.sha256(bytes(str(corpus[:length]),'utf8')).hexdigest(),
                 teacher_forced=True,memory=memory(torch.device('cuda:0')),**report)
            if backend=='expanded': reference_outputs=torch.cat(outputs,1)
            else:
                delta=torch.cat(outputs,1)-reference_outputs
                rel=float(delta.norm()/reference_outputs.norm().clamp_min(1e-12))
                agreement=float((torch.cat(outputs,1).argmax(-1)==reference_outputs.argmax(-1)).float().mean())
                emit(args.output,'baseline_logits',total_tokens=length,relative_l2=rel,top1_agreement=agreement,max_abs=float(delta.abs().max()))
                if rel>.05: raise RuntimeError('Whole-model BF16 reordering drift exceeds pilot gate')
        del saved,cache,reference_outputs,outputs,logits
        adapter.clear(); gc.collect(); torch.cuda.empty_cache()

    # Baseline and fractions share exactly the same complete, reference prefill.
    for length in lengths:
        for task in ('needle','two_hop'):
            for sample in range(args.samples):
                prompt,answer=sample_prompt(tok,corpus,length,task,123+sample,args.max_new)
                adapter.clear(); adapter.history_fraction=1
                adapter.decode_backend='absorbed'; adapter.key_tile=4096
                cache=DynamicCache(config=model.config)
                n=prompt.shape[1]
                for start in range(0,n,512): logits=forward(prompt[:,start:start+512],cache,start)
                saved=copy.deepcopy(cache); first=logits.clone()
                for backend,fraction in (('expanded',1.),('absorbed',1.),('absorbed',.5),('absorbed',.25),('absorbed',.1)):
                    adapter.decode_backend=backend
                    adapter.history_fraction=fraction; adapter.key_tile=4096
                    adapter.selection_stats=[]
                    cache=copy.deepcopy(saved)
                    for st in adapter.stores.values(): st.length=n
                    logits=first.clone(); generated=[]
                    stopped_eos=False
                    for step in range(args.max_new):
                        next_id=int(logits[:,-1].argmax(-1).item())
                        if next_id==tok.eos_token_id:
                            stopped_eos=True
                            break
                        generated.append(next_id)
                        logits=forward(torch.tensor([[next_id]]),cache,n+step)
                        if not torch.isfinite(logits).all(): raise RuntimeError('Nonfinite quality logits')
                    prediction=tok.decode(generated,skip_special_tokens=True)
                    scores=adapter.selection_stats
                    emit(args.output,'quality_sample',task=task,sample=sample,target_tokens=length,
                         actual_prompt_tokens=n,prompt_sha256=hashlib.sha256(prompt.numpy().tobytes()).hexdigest(),
                         backend=backend,fraction=fraction,answer=answer,prediction=prediction,
                         generated_tokens=len(generated),max_new=args.max_new,
                         stopped_eos=stopped_eos,hit_output_limit=not stopped_eos,
                         selection_scope='decode_only_after_identical_complete_prefill',
                         correct=answer in re.findall(r'\b\d{7}\b',prediction),
                         oracle_full_scan=fraction<1,
                         selector_uses_answer=False,selected_stats=scores)
                del saved,cache,first,logits
                adapter.clear(); gc.collect(); torch.cuda.empty_cache()
    adapter.close()
    emit(args.output,'validation_complete',real_1M_quality=False,optimization_space_proven=False)


if __name__=='__main__':
    main()
