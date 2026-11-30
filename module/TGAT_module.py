import torch
from .common.embed_module import GraphAttnEmbedding
from .common.time_module import TimeEncoder

class TGATEmbedding(GraphAttnEmbedding):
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
        super(TGATEmbedding,self).__init__(
            node_dim=node_dim,
            edge_dim=edge_dim,
            latent_dim=latent_dim,
            embed_dim=embed_dim,
            time_dim=time_dim,
            time_encoder=time_encoder,
            n_neighbor=n_neighbor,
            n_layer=n_layer,
            n_head=n_head
        )

    def embedding(self,
            tar:torch.Tensor,
            tar_t:torch.Tensor,
            n_layer:int=1
        ):
        """
        Temporal Neighbor -> 이전 edge_event의 event_t을 query_time으로 수집.

        Input:
            tar: [n_tar,]
            tar_t: [n_tar,]
            n_layer: int
        Return:
            embedded_tar_ft: [n_tar,embed_dim]
        """
        if n_layer==0:
            return self.graph.node_ft[tar] # [n_tar,node_dim]

        ### 1. get tar_vec
        tar_vec=self.embedding(
            tar=tar,
            tar_t=tar_t,
            n_layer=n_layer-1
        ) # [n_tar,node_dim] if n_layer=1 else # [n_tar,embed_dim]

        ### 2. get tar_ts_vec
        tar_ts=torch.zeros_like(tar,dtype=torch.float32,device=tar.device).unsqueeze(-1) # [n_tar,1]
        tar_ts_vec=self.time_encoder(tar_ts) # [n_tar,time_dim]

        ### 3. get temporal_neighbor
        temporal_neighbor=self.graph.get_temporal_neighbor(
            tar=tar,
            tar_t=tar_t,
            n_neighbor=self.n_neighbor,
            include_current=True if n_layer==self.n_layer else False
        )
        neighbor=temporal_neighbor["neighbor"] # [n_tar,n_neighbor]
        neighbor_mask=temporal_neighbor["neighbor_mask"] # [n_tar,n_neighbor]
        neighbor_t=temporal_neighbor["neighbor_t"] # [n_tar,n_neighbor]
        neighbor_ts=temporal_neighbor["neighbor_ts"] # [n_tar,n_neighbor]
        neighbor_edge=temporal_neighbor["neighbor_edge"] # [n_tar,n_neighbor]

        ### 4. get neighbor_ts_vec
        neighbor_ts=neighbor_ts.unsqueeze(-1) # [n_tar,n_neighbor,1]
        neighbor_ts_vec=self.time_encoder(neighbor_ts) # [n_tar,n_neighbor,time_dim]

        ### 5. get neighbor_vec
        n_tar,n_neighbor=neighbor.size()
        neighbor=neighbor.flatten() # [n_tar,n_neighbor] -> [n_tar x n_neighbor,]
        neighbor_t=neighbor_t.flatten() # [n_tar,n_neighbor] -> [n_tar x n_neighbor,]
        neighbor_vec=self.embedding(
            tar=neighbor,
            tar_t=neighbor_t,
            n_layer=n_layer-1
        ) # [n_tar x n_neighbor,node_dim] if n_layer=1 else [n_tar x n_neighbor,embed_dim] 
        neighbor_vec=neighbor_vec.reshape(n_tar,n_neighbor,-1) # -> [n_tar,n_neighbor,node_dim] or [n_tar,n_neighbor,embed_dim]

        ### 6. get neighbor_edge_ft
        neighbor_edge_ft=self.graph.edge_ft[neighbor_edge] # [n_tar,n_neighbor,edge_dim]

        ### 7. Aggregation (Temporal Graph Attention)
        embed_tar_vec=self.aggregate(
            tar_vec=tar_vec,
            tar_ts_vec=tar_ts_vec,
            neighbor_vec=neighbor_vec,
            neighbor_ts_vec=neighbor_ts_vec,
            neighbor_edge_ft=neighbor_edge_ft,
            neighbor_mask=neighbor_mask,
            n_layer=n_layer
        )
        return embed_tar_vec