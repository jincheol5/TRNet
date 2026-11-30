import torch
import torch.nn as nn

class Memory(nn.Module):
    def __init__(self,
            n_node:int,
            mem_dim:int
        ):
        super().__init__()
        self.n_node=n_node
        self.mem_dim=mem_dim

        # memory
        self.register_buffer("mem_vec",torch.zeros(self.n_node+1,self.mem_dim))
        self.register_buffer("mem_t",torch.zeros(self.n_node+1,dtype=torch.int64))

    def init_memory(self):
        self.mem_vec.zero_()
        self.mem_t.zero_()

    def detach_memory(self):
        self.mem_vec.detach_()
        self.mem_t.detach_()