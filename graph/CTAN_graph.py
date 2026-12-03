import pandas as pd
import torch
from .GNN_graph import GNN_Graph

class CTAN_Graph(GNN_Graph):
    def __init__(self,graph_df:pd.DataFrame):
        super().__init__(graph_df)

    def get_subgraph(self,
            tar:torch.Tensor,
            n_layer:int
        ):
        """
        Input:
            tar: [n_tar,]
            n_layer: int
        Return:
            node: [n_node,]
            neighbor_ft: [n_node,n_neighbor,node_dim]
            neighbor_ts: [n_node,n_neighbor,1]
            neighbor_edge_ft: [n_node,n_neighbor,edge_dim]
            neighbor_mask: [n_node,n_neighbor]
        """
        frontier=set(tar.tolist())
        nodes=frontier.copy()
        for _ in range(n_layer):
            frontier={
                neighbor
                for node_id in frontier
                for neighbor in self.in_adj[node_id]
            }-nodes
            if not frontier:
                break
            nodes.update(frontier)

        node=tar.new_tensor(sorted(nodes))
        n_neighbor=max((len(self.in_adj[node_id]) for node_id in nodes),default=0)
        snapshot_time=max((times[-1] for times in self.in_adj_t if times),default=0)
        neighbors=self.get_temporal_neighbor(
            tar=node,
            tar_t=torch.full_like(node, snapshot_time, dtype=torch.long),
            n_neighbor=n_neighbor,
            include_current=True,
        )
        neighbor_ids=neighbors["neighbor"].to(self.node_ft.device)
        edge_ids=neighbors["neighbor_edge"].to(self.edge_ft.device)
        return {
            "node":node,
            "neighbor_ft":self.node_ft[neighbor_ids].to(node.device),
            "neighbor_ts":neighbors["neighbor_ts"].unsqueeze(-1),
            "neighbor_edge_ft":self.edge_ft[edge_ids].to(node.device),
            "neighbor_mask":neighbors["neighbor_mask"],
        }
