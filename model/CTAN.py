import torch
import torch.nn as nn
from graph import CTAN_Graph
from module import MLP,TimeEncoder,Memory,CTANNeighborAttn

class CTAN(nn.Module):
    def __init__(self,
            node_dim:int,
            edge_dim:int,
            time_dim:int,
            latent_dim:int,
            n_neighbor:int,
            n_layer:int,
            n_head:int
        ):
        super().__init__()
        self.node_dim=node_dim
        self.edge_dim=edge_dim
        self.latent_dim=latent_dim

        self.n_neighbor=n_neighbor
        self.n_layer=n_layer
        self.n_head=n_head

        # time encoder
        self.time_dim=time_dim
        self.time_encoder=TimeEncoder(time_dim=time_dim)

        # initial_state_encoder
        self.init_state_encoder=nn.Linear(
            in_features=2*node_dim,
            out_features=node_dim
        )

        # attn module
        self.attn_module=CTANNeighborAttn(
            input_dim=node_dim,
            edge_dim=edge_dim,
            time_dim=time_dim,
            embed_dim=node_dim,
            n_head=n_head
        )

        # W
        self.W=nn.Parameter(torch.empty(node_dim,node_dim))
        nn.init.xavier_uniform_(self.W)
        self.bias=nn.Parameter(torch.zeros(node_dim))
        self.register_buffer("I",torch.eye(node_dim)) # Identity Matrix

        self.gamma=0.1 # 감쇠계수
        self.epsilon=0.1 # 상태 변화량의 반영 크기

        # 정규화
        self.layer_norm=nn.LayerNorm(node_dim)

        # decoder
        self.decoder=MLP(
            input_dim=2*node_dim,
            latent_dim=latent_dim,
            output_dim=1
        )

    def set_graph(self,graph:CTAN_Graph):
        self.graph=graph
        self.n_node=graph.n_node
        self.memory=Memory(n_node=self.n_node,mem_dim=self.node_dim)

    def propagate(self,
            event_src:torch.Tensor,
            event_dst:torch.Tensor,
            event_t:torch.Tensor,
            sample_src:torch.Tensor,
            sample_dst:torch.Tensor
        ):
        """
        batch eventstream내의 모든 node들과 TR_sample (pos+neg) 내의 모든 노드들에 대해 propagation.

        Input:
            event_src: [B,]
            event_dst: [B,]
            event_t: [B,]
            sample_src: [n_sample,]
            sample_dst: [n_sample,]
        Return:
            node: [n_node]
            final_state: [n_node,node_dim]
            sample_src_state: [B,node_dim]
            sample_dst_state: [B,node_dim]
        """
        ### 1. Multi-hop Neighbor Sampling
        tar=torch.cat([event_src,event_dst,sample_src,sample_dst],dim=0)
        query_time=event_t.max().item()
        multi_hop_neighbor=self.graph.multi_hop_neighbor_sampling(
            tar=tar,
            query_time=query_time,
            n_neighbor=self.n_neighbor,
            n_layer=self.n_layer
        )
        node=multi_hop_neighbor["node"] # [n_node,]
        neighbor=multi_hop_neighbor["neighbor"] # [n_node,n_neighbor]
        neighbor_edge=multi_hop_neighbor["neighbor_edge"] # [n_node,n_neighbor]
        neighbor_t=multi_hop_neighbor["neighbor_t"] # [n_node,n_neighbor]
        neighbor_mask=multi_hop_neighbor["neighbor_mask"] # [n_node,n_neighbor]


        ### 2. Initial State Generation
        pre_mem_vec=self.memory.mem_vec[node]  # [n_node,mem_dim = node_dim]
        node_ft=self.graph.node_ft[node] # [n_node,node_dim]
        node_init_state=self.init_state_encoder(torch.cat([pre_mem_vec,node_ft],dim=1)) # [n_node,node_dim]


        ### 3. CTAN Propagation
        # setting for neighbor node init state vector
        sorted_node,original_rows=node.sort()
        neighbor_rows=torch.zeros_like(neighbor)
        positions=torch.searchsorted(sorted_node, neighbor[neighbor_mask])
        neighbor_rows[neighbor_mask]=original_rows[positions]

        # get neighbor edge feature
        neighbor_edge_ft=self.graph.edge_ft[neighbor_edge] # [n_node,n_neighbor,edge_dim]

        # get time span vector
        neighbor_ts=(self.memory.mem_t[neighbor]-neighbor_t).abs() # [n_node,n_neighbor]
        neighbor_ts=neighbor_ts.masked_fill(~neighbor_mask,0)
        neighbor_ts=neighbor_ts.unsqueeze(-1) # -> [n_node,n_neighbor,1]
        neighbor_ts_vec=self.time_encoder(neighbor_ts) # [n_node,n_neighbor,1]

        # propagation
        h=node_init_state
        W_anti=self.W-self.W.T-self.gamma*self.I # anti-symmetric weight matrix 계산
        for _ in range(self.n_layer):
            # get neighbor node init state vector
            neighbor_vec=h[neighbor_rows] # [n_node,n_neighbor,node_dim]
            neighbor_vec=neighbor_vec.masked_fill(~neighbor_mask.unsqueeze(-1),0)

            # neighbor aggregation
            neighbor_aggr=self.attn_module(
                tar_vec=h,
                neighbor_vec=neighbor_vec,
                neighbor_mask=neighbor_mask,
                neighbor_ts_vec=neighbor_ts_vec,
                neighbor_edge_ft=neighbor_edge_ft
            ) # [n_node,node_dim]

            # self transformation
            self_ft=h @ W_anti.T # [n_node,node_dim]

            # state update
            h=h+self.epsilon*torch.tanh(self_ft+neighbor_aggr+self.bias) # [n_node,node_dim]

        # 정규화
        h=self.layer_norm(h)

        ### 4. return final state
        sorted_node,original_rows=node.sort()
        src_rows=original_rows[torch.searchsorted(sorted_node,sample_src)]
        dst_rows=original_rows[torch.searchsorted(sorted_node,sample_dst)]
        return {
            "propagated_node":node, # [n_node,]
            "final_state":h, # [n_node,node_dim]
            "sample_src_state":h[src_rows], # [n_sample,node_dim]
            "sample_dst_state":h[dst_rows] # [n_sample,node_dim]
        }

    def update_memory(self,
            event_src:torch.Tensor,
            event_dst:torch.Tensor,
            event_t:torch.Tensor,
            propagated_node:torch.Tensor,
            final_state:torch.Tensor
        ):
        """
        event_src, event_dst에 등장하는 노드들의 memory 업데이트.
        mem_vec -> final_state에서 해당 노드들의 state를 찾아 업데이트. 
        mem_t -> 각 노드마다 eventstream 내에서 가장 최근 event_t로 업데이트.

        Input:
            event_src: [B,]
            event_dst: [B,]
            event_t: [B,]
            propagated_node: [n_node,]
            final_state: [n_node,node_dim]
        """
        event_nodes=torch.cat((event_src,event_dst))
        active_nodes,inverse=event_nodes.unique(return_inverse=True)

        # MPS에서는 노드별 최신 시각 계산만 CPU에서 수행하고, 결과를 원래 디바이스로 돌려보냅니다.
        event_times=torch.cat((event_t,event_t))
        if event_times.device.type=="mps": # MPS scatter_reduce does not support int64 timestamps.
            event_times=event_times.cpu()
        latest_times=event_times.new_empty(active_nodes.shape)
        latest_times.scatter_reduce_(0,inverse.to(event_times.device),event_times,reduce="amax",include_self=False)

        sorted_node,original_rows=propagated_node.sort()
        active_rows=original_rows[torch.searchsorted(sorted_node,active_nodes)]
        self.memory.mem_vec[active_nodes]=final_state[active_rows]
        self.memory.mem_t[active_nodes]=latest_times.to(event_t.device)

    def forward(self,
            sample_src_state:torch.Tensor,
            sample_dst_state:torch.Tensor
        ):
        pair_vec=torch.concat([sample_src_state,sample_dst_state],dim=-1)
        return self.decoder(pair_vec).squeeze(-1) # [B,]
