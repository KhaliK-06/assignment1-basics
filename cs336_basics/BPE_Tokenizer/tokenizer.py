import pickle
from typing import Iterable, Iterator
import regex as re

class Tokenizer:
    def __init__(self, vocab, merges, special_tokens=None):
        '''
        Construct a tokenizer from a given
        vocabulary, list of merges, and (optionally) a list of special tokens. This function should accept
        the following parameters:
        vocab: dict[int, bytes]
        merges: list[tuple[bytes, bytes]]
        special_tokens: list[str] | None = None
        '''
        self.vocab = vocab
        self.merges = merges
        self.special_tokens = sorted(special_tokens or [], key=len, reverse=True)
        
        # Build reverse mapping: bytes -> token ID
        self.token_to_id = {v: k for k, v in vocab.items()}
        
        # Build merge ranks: pair -> rank (lower rank means it was learned earlier)
        self.merge_ranks = {pair: i for i, pair in enumerate(self.merges)}
        
        # GPT-2 pre-tokenization regex
        self.pat = re.compile(r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+""")
        
        # Compile regex for special tokens if provided
        if self.special_tokens:
            # Use capturing group so re.split keeps the special tokens in the result
            special_pat_str = "(" + "|".join(re.escape(t) for t in self.special_tokens) + ")"
            self.special_pat = re.compile(special_pat_str)
        else:
            self.special_pat = None


    def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None):
        '''Class method
        that constructs and returns a Tokenizer from a serialized vocabulary and list of merges (in the
        same format that your BPE training code output) and (optionally) a list of special tokens.
        This method should accept the following additional parameters:
        vocab_filepath: str
        merges_filepath: str
        special_tokens: list[str] | None = None
        '''

        with open(vocab_filepath, "rb") as f:
            vocab = pickle.load(f)
        with open(merges_filepath, "rb") as f:
            merges = pickle.load(f)
        return cls(vocab, merges, special_tokens)

    def encode(self, text: str) -> list[int]:
        'Encode an input text into a sequence of token IDs.'

        ids = []
        parts = self.special_pat.split(text) if self.special_pat else [text]

        for part in parts:
            if not part:
                continue

            if part in self.special_tokens:
                ids.append(self.token_to_id[part.encode("utf-8")])
                continue

            for match in self.pat.finditer(part):
                ids.extend(self.apply_bpe(match.group().encode("utf-8")))

        return ids

    def encode_iterable(self, iterable: Iterable[str]) -> Iterator[int]:
        '''
        Given an iterable of
            strings (e.g., a Python file handle), return a generator that lazily yields token IDs. This is
            required for memory-efficient tokenization of large files that we cannot directly load into
            memory.
        '''
        buffer = ""
        for chunk in iterable:
            buffer += chunk
            
            # Find all matches in the current buffer
            matches = list(self.pat.finditer(buffer))
            
            # We can safely process all matches except the last one, because 
            # the last match might be an incomplete pre-token (e.g., "hel" -> "hello").
            if len(matches) > 1:
                last_match = matches[-1]
                safe_end = last_match.start()
                safe_text = buffer[:safe_end]
                
                # Yield tokens for the safe part
                yield from self.encode(safe_text)
                
                # Keep the last (potentially incomplete) match in the buffer
                buffer = buffer[safe_end:]
                
        # Flush the remaining buffer
        if buffer:
            yield from self.encode(buffer)
    

    def decode(self, ids: list[int]) -> str:
        'Decode a sequence of token IDs into text.'

        byte_parts = [self.vocab[i] for i in ids]
        decoded_str = b"".join(byte_parts)
        return decoded_str.decode('utf-8', errors='replace')


    def apply_bpe(self, pretoken_bytes: bytes) -> list[int]:
        """Applies BPE merges to a single pre-token (bytes)."""
        word = tuple(bytes([b]) for b in pretoken_bytes)
        if len(word) == 1:
            return [self.token_to_id[word[0]]]
            
        while len(word) > 1:
            # Find the pair with the smallest merge rank
            best_pair = None
            best_rank = None
            
            for pair in zip(word, word[1:]):
                rank = self.merge_ranks.get(pair)
                if rank is not None:
                    if best_rank is None or rank < best_rank:
                        best_rank = rank
                        best_pair = pair
                        
            if best_pair is None:
                break
                
            # Merge the best pair
            merged_token = best_pair[0] + best_pair[1]
            new_word = []
            i = 0
            while i < len(word):
                if i < len(word) - 1 and word[i] == best_pair[0] and word[i+1] == best_pair[1]:
                    new_word.append(merged_token)
                    i += 2
                else:
                    new_word.append(word[i])
                    i += 1
            word = tuple(new_word)
            
        return [self.token_to_id[t] for t in word]
