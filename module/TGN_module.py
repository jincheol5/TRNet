import torch
import torch.nn as nn
from typing import Literal
from graph import GNN_Graph
from .common.time_module import TimeEncoder
from .common.mlp_module import MLP
from .common.embed_module import GraphAttnEmbedding

class MemoryUpdater(nn.Module):
    def __init__(self,
            mem_dim:int,
            edge_dim:int,
            time_dim:int,
            msg_dim:int,
            time_encoder:TimeEncoder,
            aggr_fn:Literal["last","mean"]="last",
            msg_fn:Literal["concat","mlp"]="concat"
        ):
        super().__init__()
        self.mem_dim=mem_dim
        self.edge_dim=edge_dim
        self.time_dim=time_dim
        self.msg_dim=msg_dim
        self.aggr_fn=aggr_fn
        self.msg_fn=msg_fn

        # module
        self.time_encoder=time_encoder
        if msg_fn=="mlp":
            self.msg_mlp=MLP(
                input_dim=mem_dim+mem_dim+time_dim+edge_dim,
                latent_dim=msg_dim,
                output_dim=msg_dim
            )

    def set_graph(self,graph:GNN_Graph):
        self.graph=graph
        self.n_node=graph.n_node

    def get_aggregated_msg(self,
            src:torch.Tensor,
            dst:torch.Tensor,
            edge:torch.Tensor,
            event_t:torch.Tensor,
            mem_vec:torch.Tensor,
            mem_t:torch.Tensor
        ):
        """
        Input:
            src: [B,]
            dst: [B,]
            edge: [B,]
            event_t: [B,]
            mem_vec: [N+1,mem_dim]
            mem_t: [N+1,]

        Return:
            aggr_node: [unique_N,]
            aggr_msg: [unique_N,2*mem_dim+time_dim+edge_dim]
            aggr_event_t: [unique_N,]
        """
        ### 1. create raw msg
        src_mem=mem_vec[src]
        dst_mem=mem_vec[dst]

        src_ts=torch.abs(event_t-mem_t[src]).unsqueeze(-1)
        dst_ts=torch.abs(event_t-mem_t[dst]).unsqueeze(-1)

        src_ts_vec=self.time_encoder(src_ts)
        dst_ts_vec=self.time_encoder(dst_ts)

        edge_ft=self.graph.edge_ft[edge]

        src_raw_msg=torch.cat([src_mem,dst_mem,src_ts_vec,edge_ft],dim=-1)
        dst_raw_msg=torch.cat([dst_mem,src_mem,dst_ts_vec,edge_ft],dim=-1)

        ### 2. concatenate messages
        nodes=torch.cat([src,dst],dim=0) # [2B,]
        msgs=torch.cat([src_raw_msg,dst_raw_msg],dim=0)
        times=torch.cat([event_t,event_t],dim=0) # [2B,]

        ### 3. unique nodes
        # inverse는 각 노드가 어떤 노드 그룹에 속하는지를 나타냄
        aggr_node,inverse,counts=torch.unique(
            nodes,
            sorted=True,
            return_inverse=True,
            return_counts=True
        )

        n_unique=aggr_node.size(0)
        msg_dim=msgs.size(-1)

        ### 4. latest interaction time for each node
        # MPS scatter_reduce does not support int64 for these reductions.
        reduce_device=torch.device("cpu") if times.device.type=="mps" else times.device
        reduce_times=times.to(reduce_device)
        reduce_inverse=inverse.to(reduce_device)
        aggr_event_t=reduce_times.new_zeros(n_unique)
        aggr_event_t.scatter_reduce_(
            dim=0,
            index=reduce_inverse,
            src=reduce_times,
            reduce="amax",
            include_self=False
        )

        ### 5. aggregate messages
        match self.aggr_fn:
            case "last":
                # 각 메시지의 원본 index
                msg_idx=torch.arange(nodes.size(0),device=reduce_device)

                # 각 노드의 가장 최근 메시지만 선택
                latest_mask=reduce_times==aggr_event_t[reduce_inverse]
                candidate_idx=msg_idx.masked_fill(~latest_mask,-1)

                # 동일 timestamp라면 마지막 index 선택
                last_idx=msg_idx.new_full((n_unique,),-1)

                last_idx.scatter_reduce_(
                    dim=0,
                    index=reduce_inverse,
                    src=candidate_idx,
                    reduce="amax",
                    include_self=True
                )

                aggr_msg=msgs[last_idx.to(msgs.device)]

            case "mean":
                # 노드별 메시지 합산
                aggr_msg=msgs.new_zeros((n_unique,msg_dim))
                aggr_msg.index_add_(dim=0,index=inverse,source=msgs)

                # 노드별 메시지 평균
                aggr_msg=aggr_msg/counts.unsqueeze(-1)

        return {
            "aggr_node":aggr_node,
            "aggr_msg":aggr_msg,
            "aggr_event_t":aggr_event_t.to(times.device)
        }

    def update_memory(self,
            node:torch.Tensor,
            msg:torch.Tensor,
            msg_t:torch.Tensor,
            mem_vec:torch.Tensor
        ):
        """
        Input:
            node: [unique_N,]
            msg: [unique_N,2*mem_dim+time_dim+edge_dim]
            msg_t: [unique_N,]
            mem_vec: [N+1,mem_dim]
        """
        if self.msg_fn==f"mlp":
            msg=self.msg_mlp(msg) # -> [unique_N,msg_dim]
        updated_result=self.update_memory_implement(
            node=node,
            msg=msg,
            msg_t=msg_t,
            mem_vec=mem_vec
        )
        return updated_result

    def update_memory_implement(self,
            node,
            msg,
            msg_t,
            mem_vec
        ):
        return NotImplemented

class GRUMemoryUpdater(MemoryUpdater):
    def __init__(self,
            mem_dim:int,
            edge_dim:int,
            time_dim:int,
            msg_dim:int,
            time_encoder:TimeEncoder,
            aggr_fn:Literal["last","mean"]="last",
            msg_fn:Literal["concat","mlp"]="concat"
        ):
        super(GRUMemoryUpdater,self).__init__(
            mem_dim=mem_dim,
            edge_dim=edge_dim,
            time_dim=time_dim,
            msg_dim=msg_dim,
            time_encoder=time_encoder,
            aggr_fn=aggr_fn,
            msg_fn=msg_fn
        )
        if self.msg_fn=="concat":
            input_size=2*mem_dim+time_dim+edge_dim
        else:
            input_size=msg_dim
        self.memory_updater=nn.GRUCell(
            input_size=input_size,
            hidden_size=mem_dim
        )

    def update_memory_implement(self,
            node:torch.Tensor,
            msg:torch.Tensor,
            msg_t:torch.Tensor,
            mem_vec:torch.Tensor
        ):
        """
        Input:
            node: [unique_N,]
            msg: [unique_N,2*mem_dim+time_dim+edge_dim] or [unique_N,msg_dim]
            msg_t: [unique_N,]
            mem_vec: [N,mem_dim]
        Return:
            node: [unique_N,]
            mem_vec: [unique_N,mem_dim]
            mem_t: [unique_N,]
        """
        pre_mem_vec=mem_vec[node] # [unique_N,mem_dim]
        updated_mem_vec=self.memory_updater(msg,pre_mem_vec) # [unique_N,mem_dim]
        return {
            "node":node, # [unique_N]
            "mem_vec":updated_mem_vec, # [unique_N,mem_dim]
            "mem_t":msg_t # [unique_N,]
        }

class TGNEmbedding(GraphAttnEmbedding):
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
            time_encoder=time_encoder,
            n_neighbor=n_neighbor,
            n_layer=n_layer,
            n_head=n_head
        )
        self.mem_dim=node_dim

    def embedding(self,
            tar:torch.Tensor,
            tar_t:torch.Tensor,
            mem_vec:torch.Tensor,
            n_layer:int=1
        ):
        """
        Temporal Neighbor -> 초기 tar_t을 query_time으로 수집.

        Input:
            tar: [n_tar,]
            tar_t: [n_tar,]
            mem_vec: [N+1,mem_dim]
            n_layer: int
        Return:
            embedded_tar_ft: [n_tar,embed_dim]
        """

        if n_layer==0:
            tar_ft=self.graph.node_ft[tar] 
            tar_mem=mem_vec[tar]
            tar_ft=tar_ft+tar_mem
            return tar_ft # [n_tar,node_dim]

        ### 1. get tar_vec
        tar_ft=self.graph.node_ft[tar] 
        tar_mem=mem_vec[tar]

        tar_vec=self.embedding(
            tar=tar,
            tar_t=tar_t,
            mem_vec=mem_vec,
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
        neighbor_ts=temporal_neighbor["neighbor_ts"] # [n_tar,n_neighbor]
        neighbor_edge=temporal_neighbor["neighbor_edge"] # [n_tar,n_neighbor]

        ### 4. get neighbor_ts_vec
        neighbor_ts=neighbor_ts.unsqueeze(-1) # [n_tar,n_neighbor,1]
        neighbor_ts_vec=self.time_encoder(neighbor_ts) # [n_tar,n_neighbor,time_dim]

        ### 5. get neighbor_vec
        n_tar,n_neighbor=neighbor.size()
        neighbor=neighbor.flatten() # [n_tar,n_neighbor] -> [n_tar x n_neighbor,]
        neighbor_query_t=tar_t.repeat_interleave(n_neighbor) # [n_tar,] -> [n_tar x n_neighbor,]
        neighbor_vec=self.embedding(
            tar=neighbor,
            tar_t=neighbor_query_t,
            mem_vec=mem_vec,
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