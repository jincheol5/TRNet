import pandas as pd
import torch

class TemporalGraph:
    def __init__(self,graph_df:pd.DataFrame):
        ### graph information
        self.graph_df=graph_df
        self.n_node=int(max(graph_df["u"].max(),graph_df["i"].max()))
        self.n_event=len(graph_df)

        # set incoming adj for GNN
        self.set_in_adj()

    def set_in_adj(self):
        # set/initialize incoming adj for GNN
        self.in_adj=[[] for _ in range(self.n_node+1)]
        self.in_adj_t=[[] for _ in range(self.n_node+1)]
        self.in_adj_edge=[[] for _ in range(self.n_node+1)]

    def update_in_adj(self,
            src:torch.Tensor,
            dst:torch.Tensor,
            event_t:torch.Tensor,
            edge:torch.Tensor
        ):
        src_list=src.cpu().tolist()
        dst_list=dst.cpu().tolist()
        event_t_list=event_t.cpu().tolist()
        edge_list=edge.cpu().tolist()
        for src,dst,t,edge_id in zip(src_list,dst_list,event_t_list,edge_list):
            self.in_adj[dst].append(src)
            self.in_adj_edge[dst].append(edge_id)
            self.in_adj_t[dst].append(t)

            # 양방향 저장
            self.in_adj[src].append(dst)
            self.in_adj_edge[src].append(edge_id)
            self.in_adj_t[src].append(t)



