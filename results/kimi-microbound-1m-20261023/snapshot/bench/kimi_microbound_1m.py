#!/usr/bin/env python3
"""One real near1M prefill, paired performance and four question branches.

All CUDA execution must run through the course queue. No replay/quantization.
"""
import argparse
import copy
import gc
import hashlib
import json
from pathlib import Path
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import torch
from transformers import AutoTokenizer,KimiLinearForCausalLM
from transformers.cache_utils import DynamicCache
from bench.kimi_capacity_probe import MODEL_ID,REVISION,emit,memory,kernel_preflight,decode_timing_report
from bench.kimi_1m_suite import make_suite,TOTAL,COMMON
from kvoffload.kimi_capacity import KimiCapacityOffload,CpuLatents,install_fla_kda
from kvoffload.kimi_microbound_capacity import CapacityMicroBoundSelector
from kvoffload.kimi_latent import absorbed_decode
from accuracy.kimi_protocol import stop_token_ids,score_code


def cache_to(cache,device):
    result=copy.deepcopy(cache);memo={}
    def visit(v):
        if id(v) in memo:return memo[id(v)]
        if isinstance(v,torch.Tensor):
            out=v.to(device);memo[id(v)]=out;return out
        memo[id(v)]=v
        if isinstance(v,dict):
            for k in list(v):v[k]=visit(v[k])
        elif isinstance(v,list):
            for i in range(len(v)):v[i]=visit(v[i])
        elif isinstance(v,tuple):
            out=tuple(visit(x) for x in v);memo[id(v)]=out;return out
        elif hasattr(v,'__dict__') and not isinstance(v,type) and not callable(v):
            for k,x in list(vars(v).items()):setattr(v,k,visit(x))
        return v
    return visit(result)


@torch.inference_mode()
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--model-dir',type=Path,required=True);ap.add_argument('--text',type=Path,required=True);ap.add_argument('--output',type=Path,required=True)
    args=ap.parse_args()
    if args.output.exists():raise ValueError('Fresh output required')
    manifest=json.loads((args.model_dir/'capacity_snapshot.json').read_text())
    assert manifest['repo_id']==MODEL_ID and manifest['revision']==REVISION
    for f,digest in manifest['metadata_sha256'].items():assert hashlib.sha256((args.model_dir/f).read_bytes()).hexdigest()==digest
    torch.set_num_threads(12);torch.manual_seed(17)
    tok=AutoTokenizer.from_pretrained(args.model_dir,trust_remote_code=True)
    corpus=tok.encode(args.text.read_text(),add_special_tokens=False)
    prefix,tail,cases,suite=make_suite(tok,corpus)
    prefix=torch.tensor(prefix)[None];common_sha=hashlib.sha256(prefix.numpy().tobytes()).hexdigest()
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cuda.enable_flash_sdp(False);torch.backends.cuda.enable_mem_efficient_sdp(False);torch.backends.cuda.enable_cudnn_sdp(False);torch.backends.cuda.enable_math_sdp(True)
    assert torch.cuda.device_count()==1
    emit(args.output,'started',model=MODEL_ID,revision=REVISION,args=vars(args),suite=suite,common_sha256=common_sha,performance_rows_expected=12,quality_rows_expected=8,limitations=['Single shared near1M passage, four fixed novel questions; small synthetic decode-only quality diagnostic.','First output token shared after complete question prefill.','Index construction on CPU during prefill; exact same16token min/max ranking, no unused coarse index.','One GPU index retained in full and fine10 controls; CPU index checkpoint, no GPU index clones.','Timing includes actual decode index update/selection/D2H/packing/H2D and argmax; prefill/reset/index upload excluded.'])
    emit(args.output,'kernel_preflight',**kernel_preflight());install_fla_kda()
    KimiLinearForCausalLM._keep_in_fp32_modules_strict=['A_log','dt_bias']
    model,info=KimiLinearForCausalLM.from_pretrained(args.model_dir,dtype=torch.bfloat16,device_map={'':'cpu'},attn_implementation='sdpa',output_loading_info=True)
    assert not any(info.get(k) for k in ('missing_keys','unexpected_keys','mismatched_keys','error_msgs'))
    model=model.eval().to('cuda:0')
    assert all(p.is_cuda and p.dtype==(torch.float32 if n.endswith(('A_log','dt_bias')) else torch.bfloat16) for n,p in model.named_parameters())
    stops=stop_token_ids(tok,model.generation_config);emit(args.output,'loaded',stop_ids=sorted(stops),memory=memory(torch.device('cuda:0')))
    captured={};handles=[]
    for idx,layer in enumerate(model.model.layers):
        if model.config.layer_types[idx]=='full_attention':
            def hook(m,inputs,kwargs,output,idx=idx):captured[idx]=(kwargs.get('hidden_states',inputs[0] if inputs else None).detach(),output[0].detach())
            handles.append(layer.self_attn.register_forward_hook(hook,with_kwargs=True))
    model(torch.tensor(corpus[:129],device='cuda:0')[None],use_cache=False,logits_to_keep=1)
    for h in handles:h.remove()
    for idx,(hidden,expected) in captured.items():
        m=model.model.layers[idx].self_attn
        c,s=m.kv_a_proj_with_mqa(hidden).split([m.kv_lora_rank,m.qk_rope_head_dim],-1);c=m.kv_a_layernorm(c);c,s=c[None],s[None]
        store=CpuLatents(129,m.kv_lora_rank,m.qk_rope_head_dim,c.dtype,pin_memory=True);store.append(c,s)
        check=CapacityMicroBoundSelector(129,fraction=1.);check.observe(m,store,c,s,0);check.promote('cuda:0')
        q=m.q_proj(hidden[:,-1:]).view(1,1,m.num_heads,m.qk_head_dim).transpose(1,2)
        result=check.decode(m,q,store);reference=absorbed_decode(m,q,store)
        torch.testing.assert_close(result,reference,rtol=0,atol=0)
        relative=float((m.o_proj(result).float()-expected[:,-1:].float()).norm()/expected[:,-1:].float().norm().clamp_min(1e-12));assert relative<=.015
        emit(args.output,'component_passed',layer=idx,relative_l2=relative)
    del captured,hidden,expected,c,s,store,check,q,result,reference
    gc.collect();torch.cuda.empty_cache()
    selector=CapacityMicroBoundSelector(TOTAL,block_size=128,micro_size=16,fraction=.1)
    adapter=KimiCapacityOffload(model,TOTAL,query_tile=512,key_tile=4096,decode_backend='absorbed',decode_key_tile=32768,selector=selector)
    def forward(ids,cache,start):
        return model(ids.to('cuda:0'),past_key_values=cache,use_cache=True,logits_to_keep=1,position_ids=torch.arange(start,start+ids.shape[1],device='cuda:0')[None],attention_mask={'full_attention':None,'linear_attention':None}).logits
    def prefill(ids,cache,start,tag):
        last=time.monotonic()
        for a in range(0,ids.shape[1],512):
            logits=forward(ids[:,a:a+512],cache,start+a)
            if time.monotonic()-last>=30:
                emit(args.output,'prefill_progress',case=tag,tokens=start+min(a+512,ids.shape[1]));last=time.monotonic()
        return logits
    start_time=time.monotonic();cache=DynamicCache(config=model.config)
    logits=prefill(prefix,cache,0,'common_1m_passage')
    common_cache=cache_to(cache,'cpu');del cache,logits
    emit(args.output,'common_prefill_complete',tokens=COMMON,seconds=time.monotonic()-start_time,cache_replay=False,index_cpu_bytes=selector.cpu_index_bytes,index_gpu_bytes=selector.index_bytes,memory=memory(torch.device('cuda:0')))
    def branch(suffix,tag):
        selector.trace_callback=None;selector.reset_cpu_prefix(COMMON)
        gc.collect();torch.cuda.empty_cache()
        for st in adapter.stores.values():st.length=COMMON
        selector.track=True;adapter.decode_backend='absorbed'
        cc=cache_to(common_cache,'cuda:0');ids=torch.tensor(suffix)[None]
        first=prefill(ids,cc,COMMON,tag);saved=cache_to(cc,'cpu');del cc
        gc.collect();torch.cuda.empty_cache();selector.promote('cuda:0');torch.cuda.synchronize()
        return saved,first,COMMON+len(suffix)
    def restore(saved,n,policy):
        cc=cache_to(saved,'cuda:0');selector.restore_device_index()
        for st in adapter.stores.values():st.length=n
        selector.track=policy=='fine10';selector.trace_callback=None;adapter.decode_backend='selected' if policy=='fine10' else 'absorbed'
        return cc
    saved,first,n=branch(tail[:432],'performance_extension');assert n==TOTAL-80
    performance_sha=hashlib.sha256(prefix.numpy().tobytes()+torch.tensor(tail[:432]).numpy().tobytes()).hexdigest()
    for mode in ('teacher_forced','greedy'):
        for repeat in range(3):
            for policy in (('full','fine10') if repeat%2==0 else ('fine10','full')):
                cache=restore(saved,n,policy);logits=first.clone();latencies=[]
                for step in range(80):
                    if step==16:
                        selector.reset_metrics();torch.cuda.synchronize();torch.cuda.reset_peak_memory_stats();wall=time.perf_counter()
                    begun=time.perf_counter();token_id=tail[432+step] if mode=='teacher_forced' else int(logits[:,-1].argmax(-1).item())
                    logits=forward(torch.tensor([[token_id]]),cache,n+step);torch.cuda.synchronize();end=time.perf_counter()
                    if step>=16:latencies.append(end-begun)
                assert torch.isfinite(logits).all()
                report=decode_timing_report(latencies,end-wall,n+16,n+80,16)
                report['sampling']=mode+'_fixed80_eos_not_stopped'
                if mode=='teacher_forced':report['includes'][0]='known next-token input construction'
                if policy=='full':
                    counts=sum(n+step+1 for step in range(16,80))*len(adapter.stores);payload=(model.config.kv_lora_rank+model.config.qk_rope_head_dim)*2
                    traffic={'selected_tokens':counts,'full_history_tokens':counts,'kv_h2d_bytes':counts*payload,'full_kv_h2d_bytes':counts*payload}
                else:traffic=dict(selector.metrics)
                emit(args.output,'performance',context_budget=TOTAL,mode=mode,repeat=repeat,policy=policy,prefix_sha256=performance_sha,traffic=traffic,index_bytes=selector.index_bytes,memory=memory(torch.device('cuda:0')),**report)
                del cache,logits
    emit(args.output,'milestone_passed',total_tokens=TOTAL,real_checkpoint_1M_pass=True,cache_replay=False)
    del saved,first
    for case in cases:
        saved,first,n=branch(case['suffix_ids'],case['task']+'/'+str(case['sample']))
        prompt_sha=hashlib.sha256(prefix.numpy().tobytes()+torch.tensor(case['suffix_ids']).numpy().tobytes()).hexdigest()
        for policy in ('full','fine10'):
            cache=restore(saved,n,policy);logits=first.clone();generated=[];stop=None
            coverage=[{'covered_layer_calls':0,'layer_calls':0} for _ in case['target_spans']]
            def trace(module,ids,history):
                for count,span in zip(coverage,case['target_spans']):
                    count['layer_calls']+=1;count['covered_layer_calls']+=int(set(span['blocks'])<=set(ids))
            if policy=='fine10':selector.trace_callback=trace
            for step in range(256):
                token_id=int(logits[:,-1].argmax(-1).item())
                if token_id in stops:stop=token_id;break
                generated.append(token_id);logits=forward(torch.tensor([[token_id]]),cache,n+step)
            selector.trace_callback=None;torch.cuda.synchronize();assert torch.isfinite(logits).all()
            prediction=tok.decode(generated,skip_special_tokens=True)
            emit(args.output,'quality',context_budget=TOTAL,task=case['task'],sample=case['sample'],policy=policy,prompt_tokens=n,prompt_sha256=prompt_sha,common_sha256=common_sha,answer=case['answer'],prediction=prediction,generated_ids=generated,generated_tokens=len(generated),stop_id=stop,hit_output_limit=stop is None,target_spans=case['target_spans'],coverage=coverage,selector_uses_answer=False,full_scan_oracle=False,traffic=dict(selector.metrics),memory=memory(torch.device('cuda:0')),**score_code(prediction,case['answer']))
            del cache,logits
        del saved,first
    adapter.close()
    emit(args.output,'experiment_complete',performance_rows=12,quality_cases=4,quality_rows=8,real_checkpoint_1M_pass=True,cache_replay=False,limitations=['Four questions share one passage, not broad task equivalence.','No quality answer or span is passed to selection.','Performance includes actual copy payload and all decode overhead; quality coverage logging timing is not a speed result.','CPU-built fine index verified identical to GPU-built fine index; no quantization.'])

if __name__=='__main__':main()
