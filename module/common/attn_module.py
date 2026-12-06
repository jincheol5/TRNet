import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from .mlp_module import MLP

class TemporalGraphAttn(nn.Module):
    def __init__(self,
            input_dim:int,
            edge_dim:int,
            time_dim:int,
            latent_dim:int,
            embed_dim:int,
            n_head:int,
            dropout:float=0.1
        ):
        super().__init__()
        self.input_dim=input_dim
        self.edge_dim=edge_dim
        self.time_dim=time_dim
        self.embed_dim=embed_dim

        # set multi-head attention module
        self.q_dim=input_dim+time_dim
        self.kv_dim=input_dim+time_dim+edge_dim
        self.multi_head_attn=nn.MultiheadAttention(
            embed_dim=self.q_dim,
            kdim=self.kv_dim,
            vdim=self.kv_dim,
            num_heads=n_head,
            dropout=dropout,
            batch_first=True
        )

        # set MLP
        self.mlp=MLP(
            input_dim=self.q_dim+input_dim,
            latent_dim=latent_dim,
            output_dim=embed_dim
        )

    def forward(self,
            tar_vec:torch.Tensor,
            tar_ts_vec:torch.Tensor,
            neighbor_vec:torch.Tensor,
            neighbor_ts_vec:torch.Tensor,
            neighbor_edge_ft:torch.Tensor,
            neighbor_mask:torch.Tensor
        ):
        """
        Input:
            tar_vec: [n_tar,input_dim]
            tar_ts_vec: [n_tar,time_dim]
            neighbor_vec: [n_tar,n_neighbor,input_dim]
            neighbor_ts_vec: [n_tar,n_neighbor,time_dim]
            neighbor_edge_ft: [n_tar,n_neighbor,edge_dim]
            neighbor_mask: [n_tar,n_neighbor]
        """
        tar_vec=tar_vec.unsqueeze(dim=1) # [n_tar,input_dim] -> [n_tar,1,input_dim]
        tar_ts_vec=tar_ts_vec.unsqueeze(dim=1) # [n_tar,input_dim] -> [n_tar,1,input_dim]

        query=torch.cat([tar_vec,tar_ts_vec],dim=2) # [n_tar,1,input_dim+time_dim]
        key=torch.cat([neighbor_vec,neighbor_ts_vec,neighbor_edge_ft],dim=2) # [n_tar,1,input_dim+time_dim+edge_dim]
        value=torch.cat([neighbor_vec,neighbor_ts_vec,neighbor_edge_ft],dim=2) # [n_tar,1,input_dim+time_dim+edge_dim]

        ### 유효한 neighbor가 없는 tar 찾은 후 전처리
        # neighbor가 없는 tar의 경우 Attention 계산이 끝난 후 해당 결과를 다시 0으로 변경.
        neighbor_mask=~neighbor_mask # key_padding_mask로 처리하기 위해 반전 연산. nn.MultiheadAttention은 key_padding_mask=True를 제외.
        invalid_neighbor_mask=neighbor_mask.all(dim=1) # [n_tar,]
        neighbor_mask[invalid_neighbor_mask,0]=False # 유효한 neighbor가 없는 tar의 첫 번째를 임시로 False(이웃 존재) 처리.

        attn_output,_=self.multi_head_attn(
            query=query,
            key=key,
            value=value,
            key_padding_mask=neighbor_mask, # true를 제외
            need_weights=False
        ) # [n_tar,1,q_dim]
        attn_output=attn_output.squeeze(1) # [n_tar,q_dim]

        # 유효한 Neighbor가 없는 Target의 Attention Output 제거
        attn_output=attn_output.masked_fill(invalid_neighbor_mask.unsqueeze(1),0.0)

        # Target Feature + Neighbor Attention Output
        tar_vec=tar_vec.squeeze(dim=1)
        tar_vec=torch.cat([attn_output,tar_vec],dim=-1) # [n_tar,q_dim+input_dim]
        output=self.mlp(tar_vec) # [n_tar,embed_dim]
        return output 

class CTANNeighborAttn(nn.Module):
    """
    CTAN의 TransformerConv 기반 Neighbor Aggregation Module.

    - Query: Target Embedding
    - Key: Neighbor Embedding + Edge Embedding
    - Value: Neighbor Embedding + Edge Embedding
    - Edge Embedding: Linear(Edge Feature || Time Encoding)
    - Root Weight 및 MLP를 사용하지 않음.
    """
    def __init__(self,
            input_dim:int,
            edge_dim:int,
            time_dim:int,
            embed_dim:int,
            n_head:int=1,
            dropout:float=0.1
        ):
        super().__init__()
        assert embed_dim%n_head==0
        self.input_dim=input_dim
        self.edge_dim=edge_dim
        self.time_dim=time_dim
        self.embed_dim=embed_dim
        self.n_head=n_head
        self.head_dim=embed_dim//n_head
        self.dropout=dropout

        # Query, Key, Value Projection
        self.lin_q=nn.Linear(input_dim,embed_dim)
        self.lin_k=nn.Linear(input_dim,embed_dim)
        self.lin_v=nn.Linear(input_dim,embed_dim)

        # Edge Feature + Time Encoding Projection
        self.lin_edge=nn.Linear(edge_dim+time_dim,embed_dim,bias=False)

    def forward(self,
            tar_vec:torch.Tensor,
            neighbor_vec:torch.Tensor,
            neighbor_mask:torch.Tensor,
            neighbor_ts_vec:torch.Tensor,
            neighbor_edge_ft:torch.Tensor
        )->torch.Tensor:
        """
        Query: Target Node의 현재 상태
        Key: Neighbor Node의 현재 상태 + Edge Attribute
        Value: Neighbor Node의 현재 상태 + Edge Attribute

        Edge Attribute: Edge Feature와 Time Encoding을 결합한 벡터
        
        Input:
            tar_vec: [n_node,input_dim]
            neighbor_vec: [n_node,n_neighbor,input_dim]
            neighbor_mask: [n_node,n_neighbor], True는 유효한 이웃
            neighbor_ts_vec: [n_node,n_neighbor,time_dim]
            neighbor_edge_ft: [n_node,n_neighbor,edge_dim]
        Return:
            neighbor_aggr: [n_node,embed_dim]
        """
        B,N,_=neighbor_vec.shape
        H=self.n_head
        D=self.head_dim
        # Neighbor가 하나도 없는 경우
        if B==0 or N==0:
            return tar_vec.new_zeros((B,self.embed_dim))

        # 1. Query, Key, Value Projection
        valid_mask=neighbor_mask.bool()
        query=self.lin_q(tar_vec)
        key=self.lin_k(neighbor_vec)
        value=self.lin_v(neighbor_vec)

        # 2. Edge Embedding
        edge_vec=torch.cat([neighbor_edge_ft,neighbor_ts_vec],dim=-1)
        edge_vec=self.lin_edge(edge_vec)

        # 동일한 Edge Embedding을 Key와 Value에 추가
        key=key+edge_vec
        value=value+edge_vec

        # 3. Multi-head Reshape
        query=query.reshape(B,1,H,D)
        key=key.reshape(B,N,H,D)
        value=value.reshape(B,N,H,D)

        # 4. Scaled Dot-product Attention
        # [B, N, H]
        attn_score=(query*key).sum(dim=-1)/math.sqrt(D)

        # 5. Neighbor Masking
        invalid_neighbor_mask=~valid_mask.any(dim=1)
        safe_mask=valid_mask.clone()
        safe_mask[invalid_neighbor_mask,0]=True
        attn_score=attn_score.masked_fill(~safe_mask.unsqueeze(-1),float("-inf"))

        # Neighbor 방향으로 Softmax
        attn_weight=torch.softmax(attn_score,dim=1)

        # 실제 Padding Neighbor의 Weight 제거
        attn_weight=attn_weight.masked_fill(~valid_mask.unsqueeze(-1),0.0)
        attn_weight=F.dropout(attn_weight,p=self.dropout,training=self.training)

        # 6. Weighted Sum
        # [B, N, H, D] -> [B, H, D]
        neighbor_aggr=(attn_weight.unsqueeze(-1)*value).sum(dim=1)

        # 7. Multi-head Concatenation
        neighbor_aggr=neighbor_aggr.reshape(B,self.embed_dim)
        return neighbor_aggr # [B = n_node,embed_dim]
