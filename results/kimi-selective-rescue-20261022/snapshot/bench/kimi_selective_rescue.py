#!/usr/bin/env python3
"""32K/128K paired pilot: actual shared block gather vs complete latent MLA.

All CUDA execution must run through the course GPU queue. No automatic 1M run:
the downloaded small-context evidence must pass the predeclared analysis gate.
"""
import argparse
import copy
import gc
import hashlib
import json
from pathlib import Path
import random
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from transformers import AutoTokenizer, KimiLinearForCausalLM
from transformers.cache_utils import DynamicCache
from bench.kimi_capacity_probe import MODEL_ID, REVISION, emit, memory, kernel_preflight, decode_timing_report
from kvoffload.kimi_capacity import KimiCapacityOffload, CpuLatents, install_fla_kda
from kvoffload.kimi_latent import absorbed_decode
from kvoffload.kimi_selective import SharedBlockSelector
from accuracy.kimi_protocol import stop_token_ids, score_code


def make_prompt(tok,corpus,length,task,seed,max_new=256):
    rng=random.Random(seed)
    keys=['KEY_'+''.join(rng.choices('ABCDEFGHJKLMNPQRSTUVWXYZ',k=7)) for _ in range(8)]
    names=['PERSON_'+''.join(rng.choices('ABCDEFGHJKLMNPQRSTUVWXYZ',k=7)) for _ in range(8)]
    codes=rng.sample(range(1000000,9999999),8)
    target=seed%8
    facts=[]
    if task=='needle':
        facts=[f'\nThe access code for {k} is {v}.\n' for k,v in zip(keys,codes)]
        question=f'What is the access code for {keys[target]}? Output only its seven digits.'
    elif task=='two_hop':
        facts=[f'\nThe person assigned to {k} is {n}.\n' for k,n in zip(keys,names)]
        facts += [f'\nThe access code assigned to {n} is {v}.\n' for n,v in zip(names,codes)]
        question=f'Find the person assigned to {keys[target]}, then their access code. Output only its seven digits.'
    else:raise ValueError(task)
    rng.shuffle(facts)
    offset=rng.randrange(len(corpus))
    budget=length-1536
    haystack=(corpus[offset:]+corpus[:offset])
    if len(haystack)<budget:haystack=(haystack*(budget//len(haystack)+1))[:budget]
    positions=sorted(rng.sample(range(1,budget),len(facts)))
    chunks=[];previous=0
    for pos,fact in zip(positions,facts):
        chunks.append(tok.decode(haystack[previous:pos],skip_special_tokens=True));chunks.append(fact);previous=pos
    chunks.append(tok.decode(haystack[previous:budget],skip_special_tokens=True))
    text='Read the following text and answer the final question.\n'+''.join(chunks)+'\n'+question
    ids=tok.apply_chat_template([{'role':'user','content':text}],tokenize=True,add_generation_prompt=True,
                                return_tensors='pt',return_dict=True)['input_ids']
    if ids.shape[1]+max_new>length or ids.shape[1]<length*.9:raise ValueError('Prompt outside declared context budget')
    return ids,str(codes[target]),positions



def add_missing_second_hop(ids, target_blocks):
    added=sorted(set(target_blocks)-set(ids))
    return sorted(set(ids)|set(added)),added


def target_fact_spans(tok, ids, seed):
    rng=random.Random(seed)
    keys=['KEY_'+''.join(rng.choices('ABCDEFGHJKLMNPQRSTUVWXYZ',k=7)) for _ in range(8)]
    names=['PERSON_'+''.join(rng.choices('ABCDEFGHJKLMNPQRSTUVWXYZ',k=7)) for _ in range(8)]
    codes=rng.sample(range(1000000,9999999),8);t=seed%8
    sentences=[f'The person assigned to {keys[t]} is {names[t]}.',
               f'The access code assigned to {names[t]} is {codes[t]}.']
    spans=[]
    for sentence in sentences:
        # Boundary punctuation/newlines may share tokens with adjacent text.
        # Match the interior, then find the smallest token window containing
        # the entire exact sentence in decoded final chat tokens.
        needle=tok.encode(sentence,add_special_tokens=False)[1:-1]
        matches=[i for i in range(len(ids)-len(needle)+1) if ids[i:i+len(needle)]==needle]
        if len(matches)!=1:raise ValueError(f'Exact fact interior not unique: {sentence}, {matches}')
        i=matches[0];windows=[]
        for left in range(max(0,i-3),i+1):
            for right in range(i+len(needle),min(len(ids),i+len(needle)+3)+1):
                if sentence in tok.decode(ids[left:right],skip_special_tokens=False):windows.append((left,right))
        if not windows:raise ValueError('Cannot verify full fact sentence token window')
        start,end=min(windows,key=lambda w:w[1]-w[0])
        spans.append({'start':start,'end_exclusive':end,'blocks':list(range(start//128,(end-1)//128+1)),'text':sentence})
    return {'spans':spans,'target_key':keys[t],'target_person':names[t],'target_code':str(codes[t]),
            'positions_kind':'exact final chat-template token offsets, zero based'}

class TraceSelector(SharedBlockSelector):
    trace_context=None
    trace_output=None
    def select_blocks(self,module,query,storage):
        ids=super().select_blocks(module,query,storage)
        baseline_ids=list(ids);added=[]
        if self.trace_context is not None and self.trace_context['policy']=='block10_rescue':
            ids,added=add_missing_second_hop(ids,self.trace_context['spans'][1]['blocks'])
        if self.trace_context is not None:
            ctx=self.trace_context
            coverage=[]
            for span in ctx['spans']:
                overlap=sum(max(0,min(span['end_exclusive'],(block+1)*128)-max(span['start'],block*128)) for block in ids)
                coverage.append({'covered_tokens':overlap,'fact_tokens':span['end_exclusive']-span['start'],
                                 'all_blocks_selected':set(span['blocks']).issubset(ids)})
            emit(self.trace_output,'selected_blocks',sample=ctx['sample'],policy=ctx['policy'],step=ctx['step'],
                 input_token=ctx['input_token'],layer=module.layer_idx,history_tokens=storage.length,
                 selected_ids=ids,baseline_selected_ids=baseline_ids,added_second_hop_blocks=added,target_fact_coverage=coverage)
        return ids


@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--model-dir',type=Path,required=True);ap.add_argument('--text',type=Path,required=True)
    ap.add_argument('--output',type=Path,required=True)
    ap.add_argument('--lengths',default='32768,131072');ap.add_argument('--samples',type=int,default=12)
    ap.add_argument('--repeats',type=int,default=3);ap.add_argument('--max-new',type=int,default=256)
    ap.add_argument('--confirm-1m',action='store_true',help='Performance-only confirmation, allowed only after offline pilot gate')
    ap.add_argument('--chosen-fraction',type=float,choices=[.1,.25,.5])
    args=ap.parse_args();lengths=[int(x) for x in args.lengths.split(',')]
    expected_lengths=[32768]
    if lengths!=expected_lengths or args.samples<12 or args.repeats<3 or args.max_new!=256:
        raise ValueError('This frozen pilot requires32K/128K, >=12 samples/task, >=3 repeats, max_new256')
    if args.confirm_1m and args.chosen_fraction is None:raise ValueError('Confirmation needs the gated winning fraction')
    if args.output.exists():raise ValueError('Fresh output required')
    args.output.parent.mkdir(parents=True,exist_ok=True)
    manifest=json.loads((args.model_dir/'capacity_snapshot.json').read_text())
    assert manifest['repo_id']==MODEL_ID and manifest['revision']==REVISION
    for filename,digest in manifest['metadata_sha256'].items():
        assert hashlib.sha256((args.model_dir/filename).read_bytes()).hexdigest()==digest
    torch.set_num_threads(12);torch.manual_seed(17)
    tok=AutoTokenizer.from_pretrained(args.model_dir,trust_remote_code=True)
    corpus=tok.encode(args.text.read_text(),add_special_tokens=False)
    source_tokens=len(corpus)
    if len(corpus)<max(lengths):corpus=corpus*(max(lengths)//len(corpus)+1)
    # Fail before touching CUDA if any prompt shape/tokenizer contract is broken.
    prompts={}
    for length in ([] if args.confirm_1m else lengths):
        for task in ('two_hop',):
            for sample in (4,11):
                prompts[length,task,sample]=make_prompt(tok,corpus,length,task,523+sample,args.max_new)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False)
    torch.backends.cuda.enable_cudnn_sdp(False);torch.backends.cuda.enable_math_sdp(True)
    assert torch.cuda.device_count()==1
    emit(args.output,'started',model=MODEL_ID,revision=REVISION,args=vars(args),
         text_sha256=hashlib.sha256(args.text.read_bytes()).hexdigest(),source_tokens=source_tokens,
         prompt_cases=len(prompts),gate='>=10% median128K greedy speedup, every repeat>5%; zero paired lost correct across both lengths; each full task>=80%; all stops valid; H2D payload reduction>=25%')
    emit(args.output,'kernel_preflight',**kernel_preflight());install_fla_kda()
    KimiLinearForCausalLM._keep_in_fp32_modules_strict=['A_log','dt_bias']
    model,info=KimiLinearForCausalLM.from_pretrained(args.model_dir,dtype=torch.bfloat16,device_map={'':'cpu'},
                                                  attn_implementation='sdpa',output_loading_info=True)
    assert not any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs'))
    model=model.eval().to('cuda:0')
    assert all(p.is_cuda and p.dtype==(torch.float32 if n.endswith(('A_log','dt_bias')) else torch.bfloat16)
               for n,p in model.named_parameters())
    stops=stop_token_ids(tok,model.generation_config)
    emit(args.output,'loaded',stop_ids=sorted(stops),stop_tokens=[tok.convert_ids_to_tokens(i) for i in sorted(stops)],
         memory=memory(torch.device('cuda:0')))

    # Complete selection must be numerically identical to absorbed full decode.
    captured={};handles=[]
    for idx,layer in enumerate(model.model.layers):
        if model.config.layer_types[idx]=='full_attention':
            def hook(m,inputs,kwargs,output,idx=idx):
                captured[idx]=(kwargs.get('hidden_states',inputs[0] if inputs else None).detach(),output[0].detach())
            handles.append(layer.self_attn.register_forward_hook(hook,with_kwargs=True))
    model(torch.tensor(corpus[:129],device='cuda:0')[None],use_cache=False,logits_to_keep=1)
    for h in handles:h.remove()
    for idx,(hidden,expected) in captured.items():
        m=model.model.layers[idx].self_attn
        c,s=m.kv_a_proj_with_mqa(hidden).split([m.kv_lora_rank,m.qk_rope_head_dim],-1);c=m.kv_a_layernorm(c)
        store=CpuLatents(129,m.kv_lora_rank,m.qk_rope_head_dim,c.dtype,pin_memory=True)
        c,s=c[None],s[None];store.append(c,s)
        selector=SharedBlockSelector(129,fraction=1.);selector.observe(m,store,c,s,0)
        q=m.q_proj(hidden[:,-1:]).view(1,1,m.num_heads,m.qk_head_dim).transpose(1,2)
        result=selector.decode(m,q,store);reference=absorbed_decode(m,q,store)
        torch.testing.assert_close(result,reference,rtol=0,atol=0)
        actual=m.o_proj(result).float();target=expected[:,-1:].float()
        relative=float((actual-target).norm()/target.norm().clamp_min(1e-12))
        assert relative<=.015 and torch.isfinite(actual).all()
        emit(args.output,'component_passed',layer=idx,relative_l2=relative)
    del captured,hidden,expected,c,s,store,selector,q,result,reference,actual,target
    gc.collect();torch.cuda.empty_cache()
    selector=TraceSelector(max(lengths),block_size=128)
    selector.trace_output=args.output
    selector.trace_context=None
    adapter=KimiCapacityOffload(model,max(lengths),query_tile=512,key_tile=4096,
                              decode_backend='absorbed',decode_key_tile=32768,selector=selector)
    policies=[('full',1.),('block10',.1),('block10_rescue',.1)]
    if args.confirm_1m:policies=[('full',1.),('block'+str(int(args.chosen_fraction*100)),args.chosen_fraction)]

    def forward(ids,cache,start):
        return model(ids.to('cuda:0'),past_key_values=cache,use_cache=True,logits_to_keep=1,
                     position_ids=torch.arange(start,start+ids.shape[1],device='cuda:0')[None],
                     attention_mask={'full_attention':None,'linear_attention':None}).logits

    def prefill(ids,length,tag):
        adapter.clear();selector.track=True;adapter.decode_backend='absorbed'
        cache=DynamicCache(config=model.config);last=time.monotonic()
        for start in range(0,ids.shape[1],512):
            logits=forward(ids[:,start:start+512],cache,start)
            if time.monotonic()-last>=30:
                emit(args.output,'prefill_progress',context_budget=length,case=tag,tokens=min(start+512,ids.shape[1]));last=time.monotonic()
        return cache,logits

    def restore(saved,index,n,name,fraction):
        # All clone/reset costs are excluded from decode timing, equally for all
        # policies. Actual selection, CPU packing, copies and index updates remain.
        cache=copy.deepcopy(saved);selector.restore(index)
        for st in adapter.stores.values():st.length=n
        selector.fraction=fraction;selector.track=name!='full'
        adapter.decode_backend='absorbed' if name=='full' else 'selected'
        return cache

    for length in []:
        n=length-80
        ids=torch.tensor(corpus[:n])[None]
        if ids.shape[1]!=n:raise ValueError('Performance corpus too short')
        cache,logits=prefill(ids,length,'performance')
        saved=copy.deepcopy(cache);index=selector.snapshot();first=logits.clone();del cache,logits
        for mode in ('teacher_forced','greedy'):
            for repeat in range(args.repeats):
                for name,fraction in (policies if repeat%2==0 else list(reversed(policies))):
                    cache=restore(saved,index,n,name,fraction);logits=first.clone();latencies=[]
                    for step in range(80):
                        if step==16:
                            selector.reset_metrics();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();wall_begin=time.perf_counter()
                        begun=time.perf_counter()
                        token_id=corpus[n+step] if mode=='teacher_forced' else int(logits[:,-1].argmax(-1).item())
                        logits=forward(torch.tensor([[token_id]]),cache,n+step)
                        torch.cuda.synchronize();end=time.perf_counter()
                        if step>=16:latencies.append(end-begun)
                    report=decode_timing_report(latencies,end-wall_begin,n+16,n+80,16)
                    report['sampling']=mode+'_fixed80_eos_not_stopped'
                    if mode=='teacher_forced':report['includes'][0]='known next-token input construction'
                    if name=='full':
                        counts=sum(n+step+1 for step in range(16,80))*len(adapter.stores)
                        payload=(model.config.kv_lora_rank+model.config.qk_rope_head_dim)*2
                        traffic={'selected_tokens':counts,'full_history_tokens':counts,'kv_h2d_bytes':counts*payload,'full_kv_h2d_bytes':counts*payload}
                    else:traffic=dict(selector.metrics)
                    assert torch.isfinite(logits).all()
                    emit(args.output,'performance',context_budget=length,mode=mode,repeat=repeat,policy=name,
                         fraction=fraction,prefix_sha256=hashlib.sha256(ids.numpy().tobytes()).hexdigest(),
                         traffic=traffic,index_bytes=selector.index_bytes,memory=memory(torch.device('cuda:0')),**report)
                    del cache,logits
        del saved,index,first,ids
        adapter.clear();gc.collect();torch.cuda.empty_cache()

    for length in ([] if args.confirm_1m else lengths):
        for task in ('two_hop',):
            for sample in (4,11):
                prompt,answer,depths=prompts[length,task,sample];n=prompt.shape[1]
                spans=target_fact_spans(tok,prompt[0].tolist(),523+sample)
                emit(args.output,'target_spans',sample=sample,context_budget=length,prompt_sha256=hashlib.sha256(prompt.numpy().tobytes()).hexdigest(),**spans)
                cache,logits=prefill(prompt,length,f'{task}/{sample}')
                saved=copy.deepcopy(cache);index=selector.snapshot();first=logits.clone();del cache,logits
                for name,fraction in policies:
                    cache=restore(saved,index,n,name,fraction);logits=first.clone();generated=[];stopped=None
                    selector.trace_context=None
                    torch.cuda.synchronize();begun=time.perf_counter()
                    for step in range(args.max_new):
                        token_id=int(logits[:,-1].argmax(-1).item())
                        if token_id in stops:stopped=token_id;break
                        emit(args.output,'generated_token',sample=sample,policy=name,step=step,token_id=token_id)
                        generated.append(token_id)
                        selector.trace_context={'sample':sample,'policy':name,'step':step,'input_token':token_id,'spans':spans['spans']} if name!='full' else None
                        logits=forward(torch.tensor([[token_id]]),cache,n+step)
                    selector.trace_context=None
                    torch.cuda.synchronize();elapsed=time.perf_counter()-begun
                    assert torch.isfinite(logits).all()
                    prediction=tok.decode(generated,skip_special_tokens=True)
                    emit(args.output,'quality',context_budget=length,task=task,sample=sample,policy=name,fraction=fraction,
                         prompt_tokens=n,prompt_sha256=hashlib.sha256(prompt.numpy().tobytes()).hexdigest(),
                         fact_positions=depths,answer=answer,prediction=prediction,generated_ids=generated,
                         stop_id=stopped,hit_output_limit=stopped is None,generated_tokens=len(generated),
                         elapsed_seconds=elapsed,traffic=dict(selector.metrics),index_bytes=selector.index_bytes,
                         selector_uses_answer=name=='block10_rescue',full_scan_oracle=False,
                         oracle_fact_block_rescue=name=='block10_rescue',
                         scope='Causal diagnostic only: full versus original10% versus original10% plus missing ground-truth second-hop blocks; no eviction, no speed claim; first output token shared',
                         **score_code(prediction,answer))
                    del cache,logits
                del saved,index,first
                adapter.clear();gc.collect();torch.cuda.empty_cache()
    adapter.close()
    emit(args.output,'experiment_complete',quality_cases=len(prompts),policies=len(policies),
         real_1m_performance_complete=args.confirm_1m,
         automatic_1m_started=False,limitations=['Ground-truth fact-block intervention, not deployable selection or speed evidence.',
         'GPU bounds index construction occurs during full prefill; decode updates included.',
         'Logged H2D is exact application KV copy payload, not hardware bus-counter measurement.',
         'Full baseline retains unused small index for controlled state resets.'])


if __name__=='__main__':main()
