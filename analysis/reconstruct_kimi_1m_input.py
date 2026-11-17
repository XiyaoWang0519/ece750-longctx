"""Reconstruct frozen prompts with original assets, CPU only; fail on drift."""
import argparse
import hashlib
import json
from pathlib import Path
import runpy


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--snapshot', type=Path, required=True)
    ap.add_argument('--events', type=Path, required=True)
    ap.add_argument('--model-dir', type=Path, required=True)
    ap.add_argument('--text', type=Path, required=True)
    ap.add_argument('--output-dir', type=Path, required=True)
    args = ap.parse_args()
    import numpy as np
    from transformers import AutoTokenizer
    args.output_dir.mkdir(parents=True, exist_ok=False)
    manifest = json.loads((args.model_dir / 'capacity_snapshot.json').read_text())
    assert manifest['revision'] == 'e1df551a447157d4658b573f9a695d57658590e9'
    for name, digest in manifest['metadata_sha256'].items():
        assert sha(args.model_dir / name) == digest, name
    for line in (args.events.parent / 'source.sha256').read_text().splitlines():
        digest, name = line.split(maxsplit=1)
        assert sha(args.snapshot / name) == digest, name
    events = [json.loads(line) for line in args.events.read_text().splitlines()]
    started = next(e for e in events if e['event'] == 'started')
    quality = [e for e in events if e['event'] == 'quality']
    tok = AutoTokenizer.from_pretrained(args.model_dir, trust_remote_code=True, local_files_only=True)
    source = args.text.read_text()
    corpus = tok.encode(source, add_special_tokens=False)
    suite = runpy.run_path(str(args.snapshot / 'bench/kimi_1m_suite.py'))
    prefix, _, cases, meta = suite['make_suite'](tok, corpus)
    def digest_ids(ids):
        return hashlib.sha256(np.asarray(ids, dtype='<i8').tobytes()).hexdigest()
    assert digest_ids(prefix) == started['common_sha256']
    assert meta == started['suite']
    decoded = tok.decode(prefix, skip_special_tokens=False)
    audit = []
    short = []
    arrays = {'prefix': np.asarray(prefix, dtype='<i8')}
    for case in cases:
        rows = [e for e in quality if (e['task'], e['sample']) == (case['task'], case['sample'])]
        assert len(rows) == 2
        ids = prefix + case['suffix_ids']
        for row in rows:
            assert digest_ids(ids) == row['prompt_sha256']
            assert len(ids) == row['prompt_tokens']
            assert case['answer'] == row['answer']
            assert case['target_spans'] == row['target_spans']
            assert tok.decode(row['generated_ids'], skip_special_tokens=True) == row['prediction']
        for span in case['target_spans']:
            assert tok.decode(prefix[span['start']:span['end_exclusive']], skip_special_tokens=False).strip() == span['text']
        arrays[f"{case['task']}_{case['sample']}_suffix"] = np.asarray(case['suffix_ids'], dtype='<i8')
        suffix = tok.decode(case['suffix_ids'], skip_special_tokens=False)
        facts = [span['text'] for span in case['target_spans']]
        import re
        entities = sorted(set(re.findall(r'(?:KEY|PERSON)_[A-Z]+|\d{7}', ' '.join(facts))))
        counts = {entity: {'background': source.count(entity), 'passage': decoded.count(entity)} for entity in entities}
        assert all(item['background'] == 0 for item in counts.values())
        for entity, item in counts.items():
            assert item['passage'] == sum(fact.count(entity) for fact in facts)
        audit.append({'task': case['task'], 'sample': case['sample'], 'prompt_tokens': len(ids),
                      'prompt_sha256': digest_ids(ids), 'suffix_rendered': suffix,
                      'facts': facts, 'entity_counts': counts})
        if case['task'] == 'two_hop':
            key = re.search(r'KEY_[A-Z]+', facts[0]).group()
            person = re.search(r'PERSON_[A-Z]+', facts[0]).group()
            question = f'Find the person assigned to {key}, then their access code. Output only its seven digits.'
            for order in ('code_then_link', 'link_then_code'):
                ordered = facts[::-1] if order == 'code_then_link' else facts
                message = 'Read the following text and answer the final question.\n' + '\n'.join(ordered) + '\n' + question
                prompt = tok.apply_chat_template([{'role': 'user', 'content': message}], tokenize=True,
                                                 add_generation_prompt=True, return_dict=True)['input_ids']
                short.append({'id': f"two_hop_{case['sample']}_{order}", 'original_sample': case['sample'],
                              'order': order, 'message': message, 'prompt_ids': prompt,
                              'prompt_sha256': digest_ids(prompt), 'answer': case['answer'], 'person': person})
    np.savez(args.output_dir / 'reconstructed_ids.npz', **arrays)
    report = {'protocol': 'kimi-1m-input-audit-v1', 'model_revision': manifest['revision'],
              'corpus_sha256': sha(args.text), 'common_sha256': digest_ids(prefix),
              'metadata_hashes_verified': True, 'source_hashes_verified': True,
              'all_original_prompt_hashes_match': True,
              'special_tokens_in_common': {str(i): {'text': tok.convert_ids_to_tokens(i), 'count': prefix.count(i)}
                                           for i in tok.all_special_ids if i in set(prefix)},
              'stop_tokens': {str(i): tok.convert_ids_to_tokens(i) for i in (163585, 163586)},
              'cases': audit}
    (args.output_dir / 'input-audit.json').write_text(json.dumps(report, indent=2) + '\n')
    protocol = {'protocol': 'kimi-two-hop-short-diagnostic-v1', 'max_new_tokens': 256,
                'sampling': 'greedy', 'seed': 17, 'backends': ['native', 'absorbed'],
                'cases': short, 'scope': 'Four short prompts, two existing entities x two fact orders; diagnostic only, not a quality benchmark.'}
    (args.output_dir / 'short-protocol.json').write_text(json.dumps(protocol, indent=2) + '\n')
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
