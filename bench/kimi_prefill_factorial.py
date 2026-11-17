"""Diagnostic-only boundary/merge factorial; never selected by production defaults."""
import torch
from kvoffload.kimi_prefill import merge_partials
from kvoffload.kimi_capacity import exact_mla_attention


def tile_parts(module, query, storage, start, key_tile=4096):
    """Identical Q/K/V and past partials for both boundary alternatives."""
    end = start + query.shape[2]
    parts = []
    for k0 in range(0, end, key_tile):
        k1 = min(end, k0 + key_tile)
        latent = storage.latent[k0:k1].to(query.device).view(1,1,k1-k0,-1)
        shared = storage.shared[k0:k1].to(query.device).view(1,1,k1-k0,-1)
        k, v = module.expand_kv(latent, shared)
        scores = (query.float() @ k.float().transpose(-1,-2)) * module.scaling
        boundary = k1 > start
        if boundary:
            qp = torch.arange(start,end,device=query.device)
            kp = torch.arange(k0,k1,device=query.device)
            scores.masked_fill_(kp[None,:] > qp[:,None], -torch.inf)
        lse = torch.logsumexp(scores,-1)
        safe = torch.where(torch.isfinite(lse),lse,0)
        out = torch.exp(scores-safe[...,None]) @ v.float()
        candidate = (out,lse)
        stable = candidate
        if boundary:
            maximum = scores.amax(-1)
            safe_max = torch.where(torch.isfinite(maximum),maximum,0)
            weights = torch.exp(scores-safe_max[...,None])
            denominator = weights.sum(-1)
            stable = ((weights @ v.float()) / denominator.clamp_min(1e-30)[...,None],
                      maximum + denominator.log())
        parts.append((candidate,stable))
    return parts


def reduce_parts(parts, boundary='lse', merge='lse'):
    """Merge exact same partial tensors with either LSE or unnormalized sums."""
    selected = [p[0 if boundary=='lse' else 1] for p in parts]
    output = torch.zeros_like(selected[0][0])
    norm = torch.full_like(selected[0][1],-torch.inf)
    denominator = torch.zeros_like(norm)
    for out,lse in selected:
        if merge == 'lse':
            output,norm = merge_partials(output,norm,out,lse)
        else:
            next_norm = torch.maximum(norm,lse)
            safe = torch.where(torch.isfinite(next_norm),next_norm,0)
            a,b = torch.exp(norm-safe),torch.exp(lse-safe)
            output = output*a[...,None] + out*b[...,None]
            denominator = denominator*a+b
            norm = next_norm
    return output if merge=='lse' else output/denominator.clamp_min(1e-30)[...,None]


def factorial_attention(module,query,storage,start,query_tile=512,key_tile=4096,stats=None,
                        boundary='lse',merge='lse',short_only=False):
    end = start+query.shape[2]
    # Hold original short-prefix behavior fixed in all four factorial cells.
    if (end<=key_tile and not short_only) or (end>key_tile and short_only):
        return exact_mla_attention(module,query,storage,start,query_tile,key_tile)
    result = query.new_empty(1,module.num_heads,query.shape[2],module.v_head_dim)
    for q0 in range(0,query.shape[2],query_tile):
        q = query[:,:,q0:q0+query_tile]
        parts = tile_parts(module,q,storage,start+q0,key_tile)
        out = reduce_parts(parts,boundary,merge)
        result[:,:,q0:q0+q.shape[2]] = out.to(query.dtype)
    return result.transpose(1,2).reshape(1,query.shape[2],-1).contiguous()


def metrics(a,b):
    a,b = a.float(),b.float()
    return {'relative_l2':float((a-b).norm()/a.norm().clamp_min(1e-30)),
            'max_abs':float((a-b).abs().max()),
            'changed_fraction':float((a!=b).float().mean())}


def fixed_input_probe(module,query,storage,start,reference):
    parts = tile_parts(module,query,storage,start)
    values = {f'{b}_{m}':reduce_parts(parts,b,m) for b in ('lse','max') for m in ('lse','max')}
    result = {'start':start,'layer':module._diagnostic_layer,'comparisons':{}}
    for a,b in [('lse_lse','max_lse'),('lse_lse','lse_max'),('max_lse','max_max'),('lse_max','max_max')]:
        result['comparisons'][a+' -> '+b] = {'fp32':metrics(values[a],values[b]),
            'bf16':metrics(values[a].to(query.dtype),values[b].to(query.dtype))}
    result['versus_reference']={}
    for name,out in values.items():
        shaped=out.to(query.dtype).transpose(1,2).reshape_as(reference)
        result['versus_reference'][name]=metrics(reference,shaped)
    c,s=parts[-1]
    result['boundary_output']=metrics(c[0],s[0])
    result['boundary_lse']=metrics(c[1],s[1])
    return result
