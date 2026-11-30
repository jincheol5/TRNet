import torch
import torch.nn as nn
from typing_extensions import Literal
from graph import GNN_Graph
from module import MLP,TimeEncoder,Memory,GRUMemoryUpdater,TGNEmbedding

class ReaCH_TGN(nn.Module):
    def __init__(self,
            node_dim:int,
            edge_dim:int,
            time_dim:int,
            latent_dim:int,
            embed_dim:int,
            msg_dim:int,
            n_neighbor:int,
            n_layer:int,
            n_head:int,
            aggr_fn:Literal["last","mean"]="last",
            msg_fn:Literal["concat","mlp"]="concat"
        ):
        super().__init__()
        self.node_dim=node_dim
        self.edge_dim=edge_dim
        self.latent_dim=latent_dim
        self.embed_dim=embed_dim

        self.msg_dim=msg_dim
        self.mem_dim=node_dim

        self.n_layer=n_layer
        self.n_neighbor=n_neighbor
        self.n_head=n_head
        self.aggr_fn=aggr_fn
        self.msg_fn=msg_fn
        
        # time encoder
        self.time_dim=time_dim
        self.time_encoder=TimeEncoder(time_dim=time_dim)

        # memory updater
        self.memory_updater=GRUMemoryUpdater(
            mem_dim=self.mem_dim,
            edge_dim=edge_dim,
            time_dim=time_dim,
            msg_dim=msg_dim,
            time_encoder=self.time_encoder,
            aggr_fn=aggr_fn,
            msg_fn=msg_fn
        )

        # encoder
        self.encoder=TGNEmbedding(
            node_dim=node_dim,
            edge_dim=edge_dim,
            latent_dim=latent_dim,
            embed_dim=embed_dim,
            time_dim=time_dim,
            time_encoder=self.time_encoder,
            n_neighbor=n_neighbor,
            n_layer=n_layer,
            n_head=n_head
        )

        # decoder
        self.decoder=MLP(
            input_dim=2*embed_dim,
            latent_dim=latent_dim,
            output_dim=1
        )

    def set_graph(self,graph:GNN_Graph):
        self.graph=graph
        self.n_node=graph.n_node
        self.encoder.set_graph(graph=graph)
        self.memory_updater.set_graph(graph=graph)
        self.memory=Memory(
            n_node=self.n_node,
            mem_dim=self.mem_dim
        )

    def update_memory(self,
            src:torch.Tensor,
            dst:torch.Tensor,
            edge:torch.Tensor,
            event_t:torch.Tensor
        ):
        """
        model의 memory state 업데이트
        """
        # get aggregated msg
        aggr_result=self.memory_updater.get_aggregated_msg(
            src=src,
            dst=dst,
            edge=edge,
            event_t=event_t,
            mem_vec=self.memory.mem_vec,
            mem_t=self.memory.mem_t
        )
        aggr_node=aggr_result["aggr_node"]
        aggr_msg=aggr_result["aggr_msg"]
        aggr_event_t=aggr_result["aggr_event_t"]

        # update memory about aggr_msg
        updated_result=self.memory_updater.update_memory(
            node=aggr_node,
            msg=aggr_msg,
            msg_t=aggr_event_t,
            mem_vec=self.memory.mem_vec
        )
        node=updated_result["node"]
        mem_vec=updated_result["mem_vec"]
        mem_t=updated_result["mem_t"]
        self.memory.mem_vec[node]=mem_vec
        self.memory.mem_t[node]=mem_t

    """
    For Contrastive Learning
    - get_updated_mem_vec
    - get_embedding_result
    """
    def get_updated_mem_vec(self,
            src:torch.Tensor,
            dst:torch.Tensor,
            edge:torch.Tensor,
            event_t:torch.Tensor
        ):
        """
        ReaCH-TGN의 Contrastive Learning을 위한 함수
        Temporal Augmentation 된 eventstream에 대해서 업데이트가 수행된 메모리 결과 반환

        Return: 
            updated_mem_vec: [n_node+1,mem_dim]
        """
        mem_vec=self.memory.mem_vec
        mem_t=self.memory.mem_t
        aggr_result=self.memory_updater.get_aggregated_msg(
            src=src,
            dst=dst,
            edge=edge,
            event_t=event_t,
            mem_vec=mem_vec,
            mem_t=mem_t
        )
        updated_result=self.memory_updater.update_memory(
            node=aggr_result["aggr_node"],
            msg=aggr_result["aggr_msg"],
            msg_t=aggr_result["aggr_event_t"],
            mem_vec=mem_vec
        )
        updated_mem_vec=mem_vec.clone()
        updated_mem_vec[updated_result["node"]]=updated_result["mem_vec"]
        return updated_mem_vec

    def get_embedding_result(self,
            src:torch.Tensor,
            dst:torch.Tensor,
            event_t:torch.Tensor,
            mem_vec:torch.Tensor
        ):
        """
        ReaCH-TGN의 Contrastive Learning을 위한 함수
        """
        embedded_tar_vec=self.encoder.embedding(
            tar=torch.concat([src,dst],dim=0) ,
            tar_t=torch.cat([event_t,event_t],dim=0),
            mem_vec=mem_vec,
            n_layer=self.n_layer
        )
        src_vec,dst_vec=embedded_tar_vec.chunk(2,dim=0)
        return {
            "src_vec":src_vec,
            "dst_vec":dst_vec
        }

    def forward(self,
            src:torch.Tensor,
            dst:torch.Tensor,
            event_t:torch.Tensor
        ):
        ### encoding
        embedded_tar_vec=self.encoder.embedding(
            tar=torch.concat([src,dst],dim=0) ,
            tar_t=torch.cat([event_t,event_t],dim=0),
            mem_vec=self.memory.mem_vec,
            n_layer=self.n_layer
        )

        ### decoding 
        src_vec,dst_vec=embedded_tar_vec.chunk(2,dim=0)
        pair_vec=torch.concat([src_vec,dst_vec],dim=-1)
        return self.decoder(pair_vec).squeeze(-1) # [B,]
