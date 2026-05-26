import re
import json

def word_tokenize_sentence(sentence, vocabulary=None):
    # split on spaces
    words = sentence.split()
    tokens = []
    
    for word in words:
        # find special tokens
        if word.startswith('<') and word.endswith('>'):
            tokens.append(word)  # Behoud special token
        else:
            # user lowercase and split interpunction from words otherwise
            word_lower = word.lower()
            word_split = re.sub(r'([.,!?;:\-"\'])', r' \1 ', word_lower)
            tokens.extend([t for t in word_split.split() if t])
    
    if vocabulary is not None:
        tokens = [vocabulary.get(token, vocabulary["<UNK>"]) for token in tokens]
    
    return tokens



def load_jip_janneke_text(file_path):

    data = []
    characters = set()
    tokens = set()
    n_words = 0
    with open(file_path, 'r', encoding='utf-8') as f:
        for line in f.readlines():
            if line == "\n":
                continue
            if line[0] != " ": # new paragraphs start with 2/3 spaces, so this is not an new paragraph
                data[-1]["body"][-1] += f" {line.strip()}"
            elif line[0:5] == "     ": # titles start with a lot of spaces
                data.append({
                    "title": line.strip(),
                    "body": []
                })
            else:
                data[-1]["body"].append(line.strip())

            characters = characters.union(set(line.strip()))
            words = set(word_tokenize_sentence(line.strip()))

            tokens = tokens.union(words)
            n_words += len(words)
    return data, characters, tokens, n_words

def load_json_text(file_path):
    data = []
    characters = set()
    tokens = set()
    n_words = 0

    with open(file_path) as json_file:
        json_data = json.load(json_file)

        for item in json_data:
            data.append(item)

            for sentence in item["body"]:

                characters = characters.union(set(sentence))
                words = set(word_tokenize_sentence(sentence))

                tokens = tokens.union(words)
                n_words += len(words)
    return data, characters, tokens, n_words


def create_vocabulary(tokens, special_tokens=None, save=False):
    if special_tokens is None:
        special_tokens = ["<PAD>", "<UNK>", "<START>", "<END>", "<NEWLINE>"]
    
    # Add special tokens first so they get low indices
    all_tokens = set(special_tokens).union(tokens)
    vocab_list = sorted(list(all_tokens))
    word_to_idx = {word: idx for idx, word in enumerate(vocab_list)}

    if save:
        with open('vocab.json', 'w', encoding='utf-8') as f:
            json.dump(word_to_idx, f, ensure_ascii=False, indent=2)

    return word_to_idx

def tokens_to_sentence(tokens, vocabulary):
    idx_to_word = {idx: word for word, idx in vocabulary.items()}
    words = [idx_to_word.get(token, "<UNK>") for token in tokens]

    return " ".join(words)

if __name__ == '__main__':

    stories, characters, tokens, n_tokens = load_jip_janneke_text("data/823174651-129-Jip-en-Janneke-1.txt")
    # stories, characters, tokens, n_tokens = load_json_text("data/gpt_avi_m3.json")

    vocabulary = create_vocabulary(tokens, save=True)

    print(f"Vocabulary size: {len(vocabulary)}")
    print(f"Total tokens in corpus: {n_tokens}")



    # test
    print(word_tokenize_sentence("Dat zei ik je toch al, bromt de kapper.", vocabulary))

    print(stories[3])