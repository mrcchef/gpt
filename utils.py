import torch
import os
import numpy as np

def get_device() -> str:
    """Return the best available device: cuda > mps > cpu."""
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"

def load_tokens(filename:str):
    npt = np.load(filename)
    npt = npt.astype(np.int32)
    return torch.tensor(npt,dtype=torch.long)

class DataLoaderLite:
    """Streams (x,y) batches from the FineWeb-Edu Shards in data_root"""

    def __init__(self, B:int, T:int, process_rank:int=0, num_process:int=1, split:str="train", data_root:str = "edu_fineweb"):
        assert split in {"train","val"}, f"split must be 'train' or 'val', got {split!r}"
        self.B = B
        self.T = T
        self.process_rank=process_rank
        self.num_process=num_process

        shards = sorted(s for s in os.listdir(data_root) if split in s and s.endswith(".npy"))
        self.shards= [os.path.join(data_root,s) for s in shards]
        assert len(self.shards) > 0, f"no shards found for split {split!r} in {data_root}"

        if process_rank==0:
            print(f"found {len(self.shards)} shards for split {split}")

        self.reset()

    def _load_shard(self, index: int):
        """Load shard `index` and check it holds at least one full round."""
        self.current_shard = index
        self.tokens = load_tokens(self.shards[index])
        needed = self.B * self.T * self.num_process + 1  # one full round, +1 for y
        assert len(self.tokens) >= needed, (
            f"shard {self.shards[index]} has {len(self.tokens)} tokens, "
            f"but one round of B*T*num_process needs {needed}"
        )

    def reset(self):
        self._load_shard(0)
        self.current_position = self.B * self.T * self.process_rank

    def next_batch(self):
        B, T, process_rank, num_process = self.B, self.T, self.process_rank, self.num_process
        
        buff = self.tokens[self.current_position : self.current_position + B * T + 1]
        x = buff[: B * T].view(B, T)
        y = buff[1:].view(B, T)
        self.current_position += B * T * num_process
        # read the next row only if every rank gets a full batch from it, else all
        # ranks move to the next shard together. round_start (rank 0's position) is
        # the same on every rank, so every rank makes the same decision.
        round_start = self.current_position - B * T * process_rank
        if round_start + (B * T * num_process + 1) > len(self.tokens):
            self._load_shard((self.current_shard + 1) % len(self.shards))
            self.current_position = B * T * process_rank

        return x, y

    def state(self)->dict:
        return {
            "shard": self.current_shard,
            "position":self.current_position - self.B * self.T*self.process_rank
        }

    def load_state(self,state:dict):
        self._load_shard(state["shard"])
        self.current_position=state["position"]+ self.B * self.T*self.process_rank