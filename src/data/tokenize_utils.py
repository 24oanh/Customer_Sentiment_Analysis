"""
Tokenize câu với dấu câu tách thành token riêng.

Dùng khi gán BIO từ aspect spans (character-level): gold span không gồm dấu câu
(VD "sushi" 19:24 trong "good sushi."). Nếu tokenize bằng split() hoặc \\S+ thì
"sushi." là một token và bị gán cả nhãn aspect -> model học aspect dính dấu câu.
"""
import re


def tokenize_words_punct_separate(sentence: str) -> list[tuple[str, int, int]]:
    """
    Tokenize theo từ, tách leading/trailing punctuation thành token riêng.

    Returns:
        List[(token_string, char_start, char_end)]
    VD: "Serves really good sushi." -> ("Serves",0,6), ("really",7,13), ("good",14,18), ("sushi",19,24), (".",24,25)
    """
    result = []
    offset = 0
    for raw in sentence.split():
        start = sentence.find(raw, offset)
        if start == -1:
            continue
        end = start + len(raw)
        offset = end

        lead = re.match(r"^[^\w]*", raw).group(0)
        trail = re.search(r"[^\w]*$", raw).group(0)
        core_start = start + len(lead)
        core_end = end - len(trail)

        if lead:
            result.append((lead, start, core_start))
        if core_end > core_start:
            result.append((raw[len(lead) : len(raw) - len(trail)], core_start, core_end))
        if trail:
            result.append((trail, core_end, end))
    return result
