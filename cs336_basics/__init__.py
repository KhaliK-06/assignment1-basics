import importlib.metadata
from .BPE_Tokenizer import train_bpe, tokenizer
from . import basic_blocks, transformer_block


try:
    __version__ = importlib.metadata.version("cs336_basics")
except importlib.metadata.PackageNotFoundError:
    pass
