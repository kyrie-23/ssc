"""Gold tokens at the start of an answer; never insert an unobserved space."""
TOKEN_CONVENTION = 'answer_start_no_added_space_v2'


def answer_tokens(tokenizer, answer):
    return list(tokenizer.encode(answer.strip(), add_special_tokens=False))


def divergent_pair(aa, bb):
    for j, (a, b) in enumerate(zip(aa, bb)):
        if a != b:
            return j, int(a), int(b)
    return -1, -1, -1


def require_current_convention(metadata):
    if metadata.get('token_convention_id') != TOKEN_CONVENTION:
        raise ValueError('Legacy/unknown token means: rebuild with compute_empirical_means.py '
                         'into a new directory using answer-start tokenization v2')
