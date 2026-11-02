"""Four preregistered queries sharing one near1M passage; no answer-fed selection."""
import random

TOTAL=1048576
COMMON=TOTAL-512


def make_suite(tok,corpus):
    rng=random.Random(20261023)
    def name(prefix):return prefix+''.join(rng.choices('ABCDEFGHJKLMNPQRSTUVWXYZ',k=7))
    needle=[name('KEY_') for _ in range(8)]
    keys=[name('KEY_') for _ in range(8)];people=[name('PERSON_') for _ in range(8)]
    codes=[str(v) for v in rng.sample(range(1000000,9999999),16)]
    facts=[(f'\nThe access code for {key} is {codes[i]}.\n',('needle',i)) for i,key in enumerate(needle)]
    facts += [(f'\nThe person assigned to {key} is {people[i]}.\n',('link',i)) for i,key in enumerate(keys)]
    facts += [(f'\nThe access code assigned to {person} is {codes[8+i]}.\n',('code',i)) for i,person in enumerate(people)]
    rng.shuffle(facts)
    marker='UNIQUE_CORPUS_PLACEHOLDER_20261023'
    rendered=tok.apply_chat_template([{'role':'user','content':marker}],tokenize=False,add_generation_prompt=True)
    if rendered.count(marker)!=1:raise ValueError('Ambiguous chat marker')
    header,footer=rendered.split(marker)
    header_ids=tok.encode(header,add_special_tokens=False);footer_ids=tok.encode(footer,add_special_tokens=False)
    # Template control tokens must survive segmentation, including chat end.
    native=tok.apply_chat_template([{'role':'user','content':marker}],tokenize=True,add_generation_prompt=True,return_dict=True)['input_ids']
    manual=header_ids+tok.encode(marker,add_special_tokens=False)+footer_ids
    if tok.decode(native,skip_special_tokens=False)!=tok.decode(manual,skip_special_tokens=False):raise ValueError('Template segmentation changes rendered message')
    lead=tok.encode('Read the following text and answer the final question.\n',add_special_tokens=False)
    encoded=[(tok.encode(text,add_special_tokens=False),tag,text) for text,tag in facts]
    budget=COMMON-len(header_ids)-len(lead)-sum(len(v[0]) for v in encoded)
    if budget<1:raise ValueError('Invalid passage budget')
    source_tokens=len(corpus);repeated=source_tokens<budget+512
    hay=(corpus*((budget+512)//source_tokens+1))[:budget+512]
    positions=sorted(rng.sample(range(512,budget-512),len(encoded)))
    prefix=header_ids+lead;previous=0;spans={}
    for pos,(tokens,tag,text) in zip(positions,encoded):
        prefix+=hay[previous:pos];start=len(prefix);prefix+=tokens
        spans[tag]={'start':start,'end_exclusive':len(prefix),'blocks':list(range(start//128,(len(prefix)-1)//128+1)),'text':text.strip()};previous=pos
    prefix+=hay[previous:budget]
    assert len(prefix)==COMMON
    cases=[]
    for task,indices in (('needle',(1,6)),('two_hop',(2,5))):
        for sample,index in enumerate(indices):
            if task=='needle':
                question=f'\nWhat is the access code for {needle[index]}? Output only its seven digits.'
                answer=codes[index];target=[spans['needle',index]]
            else:
                question=f'\nFind the person assigned to {keys[index]}, then their access code. Output only its seven digits.'
                answer=codes[8+index];target=[spans['link',index],spans['code',index]]
            suffix=tok.encode(question,add_special_tokens=False)+footer_ids
            if COMMON+len(suffix)+256>TOTAL:raise ValueError('Question/output exceeds1M capacity')
            cases.append({'task':task,'sample':sample,'suffix_ids':suffix,'answer':answer,'target_spans':target})
    return prefix,hay[budget:budget+512],cases,{'seed':20261023,'common_tokens':COMMON,'source_tokens':source_tokens,'corpus_repeated':repeated,'cache_replay':False,'source_note':'Repeated corpus token stream is fully processed by the model; no KV replay.', 'case_count':4,'independent_passages':1}
