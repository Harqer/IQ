"""Prompt convention shared with training's raw-text document stream."""


def prompt_ids(tokenizer, text, vocab_size):
    # Training appends EOS only at a completed document boundary. An open
    # continuation is neither a new chat template nor a finished document.
    ids = list(tokenizer.encode(text, add_special_tokens=False))
    if not ids or any(type(i) is not int or not 0 <= i < vocab_size for i in ids):
        raise ValueError("empty prompt or token outside checkpoint vocabulary")
    return ids
