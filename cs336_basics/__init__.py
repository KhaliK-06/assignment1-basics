import importlib.metadata
from .BPE_Tokenizer import train_bpe, tokenizer


try:
    __version__ = importlib.metadata.version("cs336_basics")
except importlib.metadata.PackageNotFoundError:
    pass
