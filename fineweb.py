"""
FineWeb-Edu dataset for GPT-2 pretraining.

Streams HuggingFaceFW/fineweb-edu (sample-10BT), tokenizes every document with
the GPT-2 tokenizer, and writes the tokens as uint16 .npy shards:

    edu_fineweb/edu_fineweb_val_000000.npy     shard 0: validation
    edu_fineweb/edu_fineweb_train_000001.npy   shards 1..: training
    ...

Default: 11 shards of 100M tokens = 100M val + 1B train tokens, then stop.
Streaming means only the documents actually used are downloaded.

Run once, ahead of training:
    python fineweb.py
"""

import argparse
import multiprocessing as mp
import os

import numpy as np
import tiktoken
from datasets import load_dataset
from tqdm import tqdm

# GPT-2 tokenizer; created at import so every worker process has its own copy
enc = tiktoken.get_encoding("gpt2")
eot = enc._special_tokens["<|endoftext|>"]  # 50256: separates documents


def tokenize(doc: dict) -> np.ndarray:
    """One document -> uint16 tokens, starting with <|endoftext|>."""
    tokens = [eot]  # separator BEFORE every document
    tokens.extend(enc.encode_ordinary(doc["text"]))  # literal "<|endoftext|>" in text stays plain text
    tokens_np = np.array(tokens)
    assert (0 <= tokens_np).all() and (tokens_np < 2**16).all(), "token dictionary too large for uint16"
    return tokens_np.astype(np.uint16)


def write_datafile(filename: str, tokens_np: np.ndarray):
    np.save(filename, tokens_np)


def shard_filename(data_dir: str, shard_index: int) -> str:
    split = "val" if shard_index == 0 else "train"
    return os.path.join(data_dir, f"edu_fineweb_{split}_{shard_index:06d}")


def main():
    parser = argparse.ArgumentParser(description="Tokenize FineWeb-Edu into uint16 shards")
    parser.add_argument("--local_dir", default="edu_fineweb", help="output folder, relative to this file")
    parser.add_argument("--remote_name", default="sample-10BT", help="FineWeb-Edu subset")
    parser.add_argument("--shard_size", type=int, default=int(1e8), help="tokens per shard")
    parser.add_argument("--num_shards", type=int, default=11, help="1 val + (num_shards - 1) train shards")
    args = parser.parse_args()

    data_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), args.local_dir)
    os.makedirs(data_dir, exist_ok=True)

    # streaming: documents are fetched as we consume them, nothing more
    fw = load_dataset("HuggingFaceFW/fineweb-edu", name=args.remote_name, split="train", streaming=True)

    nprocs = max(1, os.cpu_count() // 2)
    with mp.Pool(nprocs) as pool:
        shard_index = 0
        all_tokens_np = np.empty((args.shard_size,), dtype=np.uint16)  # buffer for one shard
        token_count = 0
        progress_bar = None

        # imap: tokenizes in parallel, returns results in document order
        for tokens in pool.imap(tokenize, fw, chunksize=16):
            if token_count + len(tokens) < args.shard_size:
                # the document fits in the current shard
                all_tokens_np[token_count : token_count + len(tokens)] = tokens
                token_count += len(tokens)
                if progress_bar is None:
                    progress_bar = tqdm(total=args.shard_size, unit="tokens", desc=f"Shard {shard_index}")
                progress_bar.update(len(tokens))
            else:
                # shard is full: fill the remainder, write it, carry the leftover into the next shard
                remainder = args.shard_size - token_count
                all_tokens_np[token_count : token_count + remainder] = tokens[:remainder]
                if progress_bar is None:
                    progress_bar = tqdm(total=args.shard_size, unit="tokens", desc=f"Shard {shard_index}")
                progress_bar.update(remainder)
                progress_bar.close()
                progress_bar = None
                write_datafile(shard_filename(data_dir, shard_index), all_tokens_np)

                shard_index += 1
                if shard_index == args.num_shards:
                    break  # enough tokens: stop reading the stream

                leftover = tokens[remainder:]
                all_tokens_np[: len(leftover)] = leftover
                token_count = len(leftover)
                progress_bar = tqdm(total=args.shard_size, unit="tokens", desc=f"Shard {shard_index}")
                progress_bar.update(token_count)
        else:
            # the dataset ran out before num_shards: write what is left as a final, shorter shard
            if token_count != 0:
                if progress_bar is not None:
                    progress_bar.close()
                write_datafile(shard_filename(data_dir, shard_index), all_tokens_np[:token_count])
                shard_index += 1

    print(f"wrote {shard_index} shard(s) to {data_dir}")


if __name__ == "__main__":
    main()
