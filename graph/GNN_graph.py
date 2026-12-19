import pandas as pd
import numpy as np
import torch
from .temporal_graph import TemporalGraph

class GNN_Graph(TemporalGraph):
    """
    Undirected Temporal Graph
    """
    def __init__(self,graph_df:pd.DataFrame):
        super().__init__(graph_df=graph_df)

        # set node, edge feature
        self.set_node_ft()
        self.set_edge_ft()

        # set incoming adj for GNN
        self.set_in_adj()

    def to_device(self,device:torch.device):
        self.node_ft=self.node_ft.to(device)
        self.edge_ft=self.edge_ft.to(device)

    def set_node_ft(self,node_dim:int=172):
        self.node_dim=node_dim
        self.node_ft=torch.zeros((self.n_node+1,node_dim),dtype=torch.float32)

    def set_edge_ft(self,edge_dim:int=172):
        self.edge_dim=edge_dim
        self.edge_ft=torch.zeros((self.n_event+1,edge_dim),dtype=torch.float32)

    def get_temporal_neighbor(self,
            tar:torch.Tensor,
            tar_t:torch.Tensor,
            n_neighbor:int,
            include_current:bool=False
        ):
        """
        두 가지 버전:
        - 현재 시점까지 포함한 이력 조회 (1-hop temporal neighbor) -> include_current=True
        - 현재 시점 이전의 이력 조회 (2-hop 이상의 temporal neighbor) -> include_current=False
        - 두 버전 모두 query 시점의 eventstream 정보 기준

        가장 최근 neighbor가 항상 마지막 칸에 오도록 정렬 (TGN github 공식 구현 방식).
        예시:
            이력 3개: [PAD, PAD, 오래된 이웃, 중간 이웃, 최신 이웃]
            이력 2개: [PAD, PAD, PAD,      오래된 이웃, 최신 이웃]

        Input:
            tar: [n_tar,]
            tar_t: [n_tar,]
            n_neighbor: int
            include_current: bool
        Return:
            neighbor: [n_tar,n_neighbor]
            neighbor_mask: [n_tar,n_neighbor]
            neighbor_t: [n_tar,n_neighbor]
            neighbor_ts: [n_tar,n_neighbor]
            neighbor_edge: [n_tar,n_neighbor]
        """
        device=tar.device
        n_tar=tar.size(0)

        neighbor=torch.zeros((n_tar,n_neighbor),dtype=torch.long)
        neighbor_edge=torch.zeros((n_tar,n_neighbor),dtype=torch.long)
        neighbor_t=torch.zeros((n_tar,n_neighbor),dtype=torch.int64)
        neighbor_ts=torch.zeros((n_tar,n_neighbor),dtype=torch.int64)

        tar=tar.detach().cpu().tolist()
        tar_t=tar_t.detach().cpu().tolist()

        for i,(tar_id,cut_time) in enumerate(zip(tar,tar_t)):
            neighbors=self.in_adj[tar_id]
            edges=self.in_adj_edge[tar_id]
            times=self.in_adj_t[tar_id]
            if not neighbors:
                continue

            # include_current=True: t <= cut_time, 포함할 이력의 마지막 위치 인덱스
            # include_current=True: t < cut_time, 포함할 이력의 첫 위치 인덱스
            cut_idx=np.searchsorted(
                times,
                cut_time,
                side="right" if include_current else "left"
            )

            # 최근 n_neighbor개 선택
            start_idx=max(0,cut_idx-n_neighbor)
            selected_neighbors=neighbors[start_idx:cut_idx]
            selected_edges=edges[start_idx:cut_idx]
            selected_times=times[start_idx:cut_idx]

            n_selected=len(selected_neighbors)
            if n_selected==0:
                continue

            # 앞쪽은 padding, 뒤쪽에 실제 neighbor 저장
            offset=n_neighbor-n_selected
            neighbor[i,offset:]=torch.as_tensor(selected_neighbors,dtype=torch.long)
            neighbor_edge[i,offset:]=torch.as_tensor(selected_edges,dtype=torch.long)
            neighbor_t[i,offset:]=torch.as_tensor(selected_times,dtype=torch.int64)
            neighbor_ts[i,offset:]=cut_time-torch.as_tensor(selected_times,dtype=torch.int64)

        # set neighbor_mask
        neighbor_mask=neighbor!=0
        return {
            "neighbor":neighbor.to(device=device),
            "neighbor_mask":neighbor_mask.to(device=device),
            "neighbor_t":neighbor_t.to(device=device),
            "neighbor_ts":neighbor_ts.to(device=device),
            "neighbor_edge":neighbor_edge.to(device=device)
        }