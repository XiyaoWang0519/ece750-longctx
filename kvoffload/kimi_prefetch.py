"""Opt-in first-tile prefetch across the KDA preceding each full MLA layer.

Only full-history split is supported: next-layer query-dependent selection is
never guessed. Two bounded slots per MLA layer have explicit producer/consumer
events. The decode paths consume the prefetched cache through the same slices.
"""
from contextlib import contextmanager
from types import SimpleNamespace
import torch


def first_gpu_tile(history,share,tile):
    if history<0 or tile<1 or not 0<=share<=1:raise ValueError('invalid prefetch geometry')
    begin=int((history+1)*share)
    # The current token is not available until the target MLA is reached.
    # Cache only a full tile of already immutable history.
    end=begin+tile
    return (begin,end) if end<=history else None


class TileCache:
    def __init__(self,store,tile,device):
        self.stream=torch.cuda.Stream(device=device);self.slots=[];self.index=-1;self.range=None
        self.stats=dict(prefetch_bytes=0,hit_bytes=0,hits=0,misses=0)
        for _ in range(2):
            self.slots.append(dict(latent=torch.empty((tile,store.latent.shape[-1]),dtype=store.latent.dtype,device=device),
                shared=torch.empty((tile,store.shared.shape[-1]),dtype=store.shared.dtype,device=device),
                ready=torch.cuda.Event(),consumed=torch.cuda.Event(),used=False))
        self.stream.wait_stream(torch.cuda.current_stream(device))

    def schedule(self,store,span):
        self.range=span
        if span is None:return
        self.index=(self.index+1)%2;s=self.slots[self.index];a,b=span
        with torch.cuda.stream(self.stream):
            if s['used']:self.stream.wait_event(s['consumed'])
            for key in ('latent','shared'):
                s[key].copy_(getattr(store,key)[a:b],non_blocking=True)
                self.stats['prefetch_bytes']+=s[key].numel()*s[key].element_size()
            s['ready'].record(self.stream)

    def read(self,store,key,sl):
        if self.range!=(sl.start,sl.stop):
            if key=='latent':self.stats['misses']+=1
            return getattr(store,key)[sl]
        s=self.slots[self.index];torch.cuda.current_stream().wait_event(s['ready'])
        self.stats['hit_bytes']+=s[key].numel()*s[key].element_size()
        if key=='latent':self.stats['hits']+=1
        return s[key]

    def finish(self):
        if self.range is not None:
            s=self.slots[self.index];s['consumed'].record();s['used']=True

    def close(self):
        self.stream.synchronize()
        for s in self.slots:
            if s['used']:s['consumed'].synchronize()


class FullHistoryPrefetch:
    def __init__(self,adapter):
        import kvoffload.kimi_split as split
        self.adapter=adapter;self.caches={};self.handles=[];self.original=split._gpu_storage
        if adapter.decode_backend!='split':raise ValueError('prefetch requires split backend')
        if getattr(adapter,'split_schedule','fixed')!='fixed':raise ValueError('prefetch requires a fixed split')
        if adapter.selector is not None and adapter.selector.fraction!=1.:
            raise ValueError('query-dependent selection cannot be prefetched as full history')
        if getattr(split,'_prefetch_installed',False):raise RuntimeError('one prefetch adapter per process')
        split._prefetch_installed=True
        class Slice:
            def __init__(self,cache,store,key):self.cache,self.store,self.key=cache,store,key
            def __getitem__(self,sl):return self.cache.read(self.store,self.key,sl)
        @contextmanager
        def gpu_storage(storage,query):
            cache=self.caches.get(id(storage)) if query.is_cuda else None
            if cache is None:
                with self.original(storage,query) as source:
                    yield source
                return
            proxy=SimpleNamespace(latent=Slice(cache,storage,'latent'),shared=Slice(cache,storage,'shared'),
                                  length=storage.length)
            try:
                yield proxy
            finally:
                cache.finish()
        self.gpu_storage=gpu_storage;split._gpu_storage=gpu_storage
        for idx in adapter.originals:
            if idx==0:continue
            def before(module,args,kwargs,idx=idx):
                hidden=args[0] if args else kwargs['hidden_states']
                if hidden.shape[1]!=1:return
                if adapter.selector is not None and adapter.selector.fraction!=1.:
                    raise ValueError('selector fraction changed while full prefetch active')
                store=adapter.stores.get(idx)
                if store is None:return
                cache=self.caches.get(id(store))
                span=first_gpu_tile(store.length,adapter.split_cpu_share,adapter.decode_key_tile)
                if span is None:
                    if cache is not None:cache.schedule(store,None)
                    return
                if cache is None:
                    cache=TileCache(store,adapter.decode_key_tile,hidden.device);self.caches[id(store)]=cache
                cache.schedule(store,span)
            self.handles.append(adapter.model.model.layers[idx-1].register_forward_pre_hook(before,with_kwargs=True))

    def close(self):
        import kvoffload.kimi_split as split
        for h in self.handles:h.remove()
        for cache in self.caches.values():cache.close()
        if split._gpu_storage is not self.gpu_storage:raise RuntimeError('prefetch storage hook changed')
        split._gpu_storage=self.original;split._prefetch_installed=False
        self.caches.clear()
