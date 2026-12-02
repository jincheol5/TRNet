import torch
import torch.nn as nn
from graph import GNN_Graph
from module import MLP,TimeEncoder,NRM,TPNet_MLPMixerBlock

class TPNet(nn.Module):
    def __init__(self,
            node_dim:int,
            edge_dim:int,
            latent_dim:int,
            embed_dim:int,
            time_dim:int,
            random_ft_dim:int,
            walk_len:int,
            time_decay_coef:float,
            n_last_event:int,
            mlp_mixer_n_layer:int
        ):
        super().__init__()
        self.node_dim=node_dim
        self.edge_dim=edge_dim
        self.latent_dim=latent_dim
        self.embed_dim=embed_dim

        self.random_ft_dim=random_ft_dim
        self.walk_len=walk_len
        self.time_decay_coef=time_decay_coef
        self.n_last_event=n_last_event
        self.mlp_mixer_n_layer=mlp_mixer_n_layer

        # time encoder
        self.time_dim=time_dim
        self.time_encoder=TimeEncoder(time_dim=time_dim)

        # MLP for Pairwise Feature Decoding
        pairwise_dim=4*(self.walk_len+1)**2
        self.pairwise_mlp=MLP(
            input_dim=pairwise_dim,
            latent_dim=4*pairwise_dim, 
            output_dim=pairwise_dim
        )

        self.auxiliary_projection=nn.Sequential(
            nn.Linear(
                in_features=self.node_dim+self.edge_dim+self.time_dim+2*pairwise_dim,
                out_features=2*self.node_dim
            ),
            nn.ReLU(),
            nn.Linear(
                in_features=2*self.node_dim,
                out_features=self.embed_dim
            )
        )

        self.auxiliary_mixers=nn.ModuleList(
            TPNet_MLPMixerBlock(n_token=self.n_last_event,embed_dim=self.embed_dim)
            for _ in range(self.mlp_mixer_n_layer)
        )

        self.decoder=MLP(
            input_dim=2*self.embed_dim+4*(self.walk_len+1)**2,
            latent_dim=self.latent_dim,
            output_dim=1,
        )

    def set_graph(self,graph:GNN_Graph):
        self.graph=graph
        self.n_node=graph.n_node
        ### set TPNet module
        self.nrm=NRM(
            n_node=self.n_node,
            random_ft_dim=self.random_ft_dim,
            walk_len=self.walk_len,
            time_decay_coef=self.time_decay_coef
        )

    @property
    def random_ft(self):
        return self.nrm.random_ft

    def LLC(self,
            src:torch.Tensor,
            dst:torch.Tensor,
            event_t:torch.Tensor
        ):
        """
        Link Likelihood Computing (LLC)
        1. Pairwise Feature Decoding
        2. Auxiliary Feature Learning
        """
        ### 1. Pairwise Feature Decoding
        # Get Random Features, [W+1,B,R] -> [B,W+1,R]
        src_random_ft=self.random_ft[:,src,:].permute(1,0,2) 
        dst_random_ft=self.random_ft[:,dst,:].permute(1,0,2)

        # Concatenation
        pair_random_ft=torch.cat([src_random_ft,dst_random_ft],dim=1) # [B,2*(W+1),R]

        # Inner Product: 모든 random feature vector 조합에 대한 내적을 계산
        pairwise_ft=torch.matmul(pair_random_ft,pair_random_ft.transpose(1,2)) # [B,2*(W+1),2*(W+1)]

        # Flatten
        pairwise_ft=pairwise_ft.flatten(start_dim=1) # [B,4*(k+1)*(k+1)]

        # Scaling
        # ReLU: Random Projection의 근사 오차로 발생할 수 있는 음수 값을 제거
        # 원래 temporal walk score는 음수가 될 수 없음
        # Log Scaling: Temporal walk 정보가 누적되면서 지나치게 커진 값을 압축하여 학습의 수치적 안정성 높임
        pairwise_ft=torch.log1p(torch.relu(pairwise_ft))

        # MLP
        pairwise_ft=self.pairwise_mlp(pairwise_ft) # [B,4*(k+1)*(k+1)]


        ### 2. Auxiliary Feature Learning
        # Get n_last_event temporal neighbor of each nodes
        src_neighbor_result=self.graph.get_temporal_neighbor(
            tar=src,
            tar_t=event_t,
            n_neighbor=self.n_last_event,
            include_current=True
        )
        src_neighbor=src_neighbor_result["neighbor"] # [B,n_neighbor]
        src_neighbor_mask=src_neighbor_result["neighbor_mask"] # [B,n_neighbor]
        src_neighbor_edge=src_neighbor_result["neighbor_edge"] # [B,n_neighbor]
        src_neighbor_ts=src_neighbor_result["neighbor_ts"] # [B,n_neighbor] 

        # node,edge,time feature
        src_neighbor_node_ft=self.graph.node_ft[src_neighbor] # [B,n_neighbor,node_dim]
        src_neighbor_edge_ft=self.graph.edge_ft[src_neighbor_edge] # [B,n_neighbor,edge_dim]
        src_neighbor_ts_ft=self.time_encoder(torch.log1p(src_neighbor_ts.unsqueeze(-1))) # [B,n_neighbor,time_dim]

        dst_neighbor_result=self.graph.get_temporal_neighbor(
            tar=dst,
            tar_t=event_t,
            n_neighbor=self.n_last_event,
            include_current=True
        )
        dst_neighbor=dst_neighbor_result["neighbor"] # [B,n_neighbor]
        dst_neighbor_mask=dst_neighbor_result["neighbor_mask"] # [B,n_neighbor]
        dst_neighbor_edge=dst_neighbor_result["neighbor_edge"] # [B,n_neighbor]
        dst_neighbor_ts=dst_neighbor_result["neighbor_ts"] # [B,n_neighbor]

        # node,edge,time feature
        dst_neighbor_node_ft=self.graph.node_ft[dst_neighbor] # [B,n_neighbor,node_dim]
        dst_neighbor_edge_ft=self.graph.edge_ft[dst_neighbor_edge] # [B,n_neighbor,edge_dim]
        dst_neighbor_ts_ft=self.time_encoder(torch.log1p(dst_neighbor_ts.unsqueeze(-1))) # [B,n_neighbor,time_dim]

        neighbors=torch.cat([src_neighbor,dst_neighbor],dim=0)
        neighbor_mask=torch.cat([src_neighbor_mask,dst_neighbor_mask],dim=0)
        neighbor_random_ft=self.random_ft[:,neighbors,:].permute(1,2,0,3)

        relative_features=[] # 길이 2인 list, 각 원소 형태: [2*B,n_neighbor,4*(W+1)**2]
        for endpoint in (src,dst):
            endpoint_ids=endpoint.repeat(2).unsqueeze(1).expand_as(neighbors)
            endpoint_random_ft=self.random_ft[:,endpoint_ids,:].permute(1,2,0,3)
            pair_ft=torch.cat([neighbor_random_ft,endpoint_random_ft],dim=-2)
            pair_ft=pair_ft @ pair_ft.transpose(-1,-2)
            relative_features.append(
                self.pairwise_mlp(torch.log1p(torch.relu(pair_ft.flatten(start_dim=-2))))
            )

        neighbor_ft=torch.cat([
            torch.cat([src_neighbor_node_ft,dst_neighbor_node_ft],dim=0),
            torch.cat([src_neighbor_ts_ft,dst_neighbor_ts_ft],dim=0),
            torch.cat([src_neighbor_edge_ft,dst_neighbor_edge_ft],dim=0),
            *relative_features
        ],dim=-1) # [2*B,n_neighbor,node_dim+time_dim+edge_dim+8*(W+1)**2]
        auxiliary_ft=self.auxiliary_projection(neighbor_ft)
        auxiliary_ft=auxiliary_ft.masked_fill(~neighbor_mask.unsqueeze(-1),0) # [2*B,n_neighbor,embed_dim]

        for mixer in self.auxiliary_mixers:
            auxiliary_ft=mixer(auxiliary_ft)
        auxiliary_ft=auxiliary_ft.mean(dim=1) # [2*B,embed_dim]

        return {
            "src_vec":auxiliary_ft[:src.size(0)],
            "dst_vec":auxiliary_ft[src.size(0):],
            "pairwise_vec":pairwise_ft
        }

    def forward(self,
            src:torch.Tensor,
            dst:torch.Tensor,
            event_t:torch.Tensor
        ):
        embedded_result=self.LLC(
            src=src,
            dst=dst,
            event_t=event_t
        )
        src_vec=embedded_result["src_vec"]
        dst_vec=embedded_result["dst_vec"]
        pairwise_vec=embedded_result["pairwise_vec"]
        pair_vec=torch.concat([src_vec,dst_vec,pairwise_vec],dim=-1) # [B,2*embed_dim + 4*(walk_len+1)**2]
        pred_logit=self.decoder(pair_vec) # [B,1]
        return pred_logit.squeeze(-1) # [B,]
