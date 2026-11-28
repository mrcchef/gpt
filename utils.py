import tiktoken
import torch

def get_device() -> str:
    """Return the best available device: cuda > mps > cpu."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


class DataLoaderLite:
    """Streams (x, y) batches of B sequences of length T from input.txt."""

    def __init__(self, B: int, T: int, process_rank: int, num_process:int ):
        self.B = B
        self.T = T
        self.process_rank=process_rank
        self.num_process=num_process

        encoding = tiktoken.get_encoding("gpt2")
        with open("input.txt") as f:
            text = f.read()
        tokens = encoding.encode(text)
        self.tokens = torch.tensor(tokens)

        if process_rank==0:
            print(f"Loaded {len(tokens)} tokens")
            print(f"1 epoch = {len(tokens) // (B * T * num_process)} batches")

        self.current_position = B * T * process_rank

    def next_batch(self):
        B, T, process_rank, num_process = self.B, self.T, self.process_rank, self.num_process
        
        buff = self.tokens[self.current_position : self.current_position + B * T + 1]
        x = buff[: B * T].view(B, T)
        y = buff[1:].view(B, T)
        self.current_position += B * T * num_process
        # reset if the *next* batch would run past the end of the data
        if self.current_position + (B * T * num_process + 1) > len(self.tokens):
            self.current_position = B * T * process_rank
        return x, y
