import torch
import torch.nn as nn
from graph import GNN_Graph
from .time_module import TimeEncoder
from .attn_module import TemporalGraphAttn

class GNNEmbedModule(nn.Module):
    def __init__(self,
            node_dim:int=172,
            edge_dim:int=172,
            latent_dim:int=344,
            embed_dim:int=172,
            time_dim:int=100,
            time_encoder:TimeEncoder|None=None,
        ):
        super().__init__()
        self.node_dim=node_dim
        self.edge_dim=edge_dim
        self.latent_dim=latent_dim
        self.embed_dim=embed_dim

        # time encoder
        self.time_dim=time_dim
        self.time_encoder=time_encoder

    def set_graph(self,graph:GNN_Graph):
        self.graph=graph
        self.n_node=graph.n_node

    def aggregate(self):
        raise NotImplementedError

    def embedding(self):
        raise NotImplementedError

class GraphAttnEmbedding(GNNEmbedModule):
    def __init__(self,
            node_dim:int=172,
            edge_dim:int=172,
            latent_dim:int=344,
            embed_dim:int=172,
            time_dim:int=100,
            time_encoder:TimeEncoder|None=None,
            n_neighbor:int=10,
            n_layer:int=1,
            n_head:int=1
        ):
        super().__init__(
            node_dim=node_dim,
            edge_dim=edge_dim,
            latent_dim=latent_dim,
            embed_dim=embed_dim,
            time_dim=time_dim,
            time_encoder=time_encoder
        )
        self.n_neighbor=n_neighbor
        self.n_layer=n_layer
        self.n_head=n_head

        # temporal graph attn layers
        self.attn_layers=torch.nn.ModuleList(
            [
                TemporalGraphAttn(
                    input_dim=node_dim if idx==0 else embed_dim,
                    edge_dim=edge_dim,
                    time_dim=time_dim,
                    latent_dim=latent_dim,
                    embed_dim=embed_dim,
                    n_head=n_head
                )
                for idx in range(n_layer)
            ]
        )

    def aggregate(self,
            tar_vec:torch.Tensor,
            tar_ts_vec:torch.Tensor,
            neighbor_vec:torch.Tensor,
            neighbor_ts_vec:torch.Tensor,
            neighbor_edge_ft:torch.Tensor,
            neighbor_mask:torch.Tensor,
            n_layer:int
        ):
        """
        Input:
            tar_vec: [n_tar,node_dim] or [n_tar,embed_dim]
            tar_ts_vec: [n_tar,time_dim]
            neighbor_vec: [n_tar,n_neighbor,node_dim] or [n_tar,n_neighbor,embed_dim]
            neighbor_ts_vec: [n_tar,n_neighbor,time_dim]
            neighbor_edge_ft: [n_tar,n_neighbor,edge_dim]
            neighbor_mask: [n_tar,n_neighbor]
            n_layer: int
        """
        aggr_module=self.attn_layers[n_layer-1]
        output=aggr_module(
            tar_vec=tar_vec,
            tar_ts_vec=tar_ts_vec,
            neighbor_vec=neighbor_vec,
            neighbor_ts_vec=neighbor_ts_vec,
            neighbor_edge_ft=neighbor_edge_ft,
            neighbor_mask=neighbor_mask
        ) # [n_tar,embed_dim]
        return output





