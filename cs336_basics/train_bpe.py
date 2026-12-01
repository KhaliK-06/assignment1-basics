import regex as re
import os
from collections import Counter, defaultdict
from typing import BinaryIO
from multiprocessing import Pool

class BPE_Trainer:
    def __init__(self, vocab_size=512, special_tokens=None):

        self.vocab_size = vocab_size
        self.special_tokens = special_tokens or []
        assert vocab_size >= 256 + len(self.special_tokens)

        self.vocab = {i: bytes([i]) for i in range(256)}
        for i, tok in enumerate(self.special_tokens):
            self.vocab[i + 256] = tok.encode("utf-8")

        self.merges = [] # list[tuple[bytes, bytes]]
        self.next_id = len(self.vocab)

        self.word_freq = defaultdict(int)
        self.pair_freq = defaultdict(int)
        self.pair_to_words = defaultdict(set)

    def train_bpe(self, input_path: str, num_processes=4):

        with open(input_path, "rb") as f:
            boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")

        tasks = [(input_path, start, end, self.special_tokens) for start, end in zip(boundaries[:-1], boundaries[1:])]

        with Pool(processes=num_processes) as pool:
            results = pool.map(pre_tokenize_chunk_worker, tasks)

        for local_freq in results:
            for word, freq in local_freq.items():
                self.word_freq[word] += freq

        self.init_stats()

        num_merges = self.vocab_size - len(self.vocab)

        for _ in range(num_merges):
            if not self.merge():
                break
            

        return self.vocab, self.merges

    def init_stats(self):
        for word, freq in self.word_freq.items():
            for pair in zip(word, word[1:]):
                self.pair_freq[pair] += freq
                self.pair_to_words[pair].add(word)

    def merge(self) -> bool:
        if not self.pair_freq:
            return False

        best_pair = max(self.pair_freq, key=lambda p:(self.pair_freq[p], p))

        new_token = (best_pair[0] + best_pair[1])
        self.vocab[self.next_id] = new_token
        self.merges.append(best_pair)

        affected_words = list(self.pair_to_words[best_pair])

        for word in affected_words:
            freq = self.word_freq[word]
            
            pair_counts = Counter(zip(word, word[1:]))
            for pair, cnt in pair_counts.items():
                self.pair_freq[pair] -= freq * cnt
                if self.pair_freq[pair] <= 0:
                    del self.pair_freq[pair]
                self.pair_to_words[pair].discard(word)
                if not self.pair_to_words[pair]:
                    del self.pair_to_words[pair]

            new_word = []
            j = 0

            while j < len(word):
                if j < len(word) - 1 and ((word[j] + word[j + 1]) == new_token):
                    new_word.append(new_token)
                    j += 2
                else:
                    new_word.append(word[j])
                    j += 1
            new_word = tuple(new_word)

            self.word_freq[new_word] += freq
            if new_word != word:
                del self.word_freq[word]

            for pair in zip(new_word, new_word[1:]):
                self.pair_freq[pair] += freq
                self.pair_to_words[pair].add(new_word)

        self.next_id += 1

        return True
        
            
def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))


def pre_tokenize_chunk_worker(args):
    file_path, start, end, special_tokens = args
    
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    local_word_freq = defaultdict(int)

    with open(file_path, "rb") as f:
        f.seek(start)
        chunk_bytes = f.read(end - start)
        chunk_text = chunk_bytes.decode("utf-8", errors="ignore")

    if special_tokens:
        special_pat = "|".join(re.escape(t) for t in special_tokens)
        segments = re.split(special_pat, chunk_text)
    else:
        segments = [chunk_text]

    for seg in segments:
        for match in re.finditer(PAT, seg):
            word_bytes = tuple(bytes([b]) for b in match.group().encode("utf-8"))
            local_word_freq[word_bytes] += 1

    return local_word_freq