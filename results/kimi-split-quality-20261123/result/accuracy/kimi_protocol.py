"""Chat termination and conservative synthetic-answer scoring for Kimi pilots."""
import re


def stop_token_ids(tokenizer, generation_config=None):
    result = set()
    for value in (getattr(tokenizer, 'eos_token_id', None),
                  getattr(generation_config, 'eos_token_id', None)):
        if isinstance(value, int):
            result.add(value)
        elif value is not None:
            result.update(int(x) for x in value)
    if '<|im_end|>' in tokenizer.all_special_tokens:
        result.add(int(tokenizer.convert_tokens_to_ids('<|im_end|>')))
    if not result:
        raise ValueError('No verified EOS/chat stop IDs')
    return result


def score_code(prediction, answer):
    """Explanations allowed; listing multiple distinct candidate codes fails."""
    numbers = set(re.findall(r'(?<!\d)\d{7}(?!\d)', prediction))
    return {'correct': numbers == {answer}, 'strict_answer_only': prediction.strip() == answer,
            'distinct_codes': sorted(numbers)}
