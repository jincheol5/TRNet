import torch
import torch.nn as nn
from graph import GNN_Graph
from module import MLP,TimeEncoder,Memory

class CTAN(nn.Module):
    def __init__(self,
            node_dim:int,
            edge_dim:int,
            time_dim:int,
            latent_dim:int,
            embed_dim:int,
            n_neighbor:int,
            n_layer:int,
            n_head:int
        ):
        super().__init__()
        self.node_dim=node_dim
        self.edge_dim=edge_dim
        self.latent_dim=latent_dim
        self.embed_dim=embed_dim

        self.n_neighbor=n_neighbor
        self.n_layer=n_layer
        self.n_head=n_head

        # time encoder
        self.time_dim=time_dim
        self.time_encoder=TimeEncoder(time_dim=time_dim)

        



        # decoder
        self.decoder=MLP(
            input_dim=2*embed_dim,
            latent_dim=latent_dim,
            output_dim=1
        )

    def set_graph(self,graph:GNN_Graph):
        self.graph=graph
        self.n_node=graph.n_node
        self.memory=Memory(n_node=self.n_node,mem_dim=self.node_dim)