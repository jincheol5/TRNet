import pandas as pd
import torch
from .GNN_graph import GNN_Graph

class CTAN_Graph(GNN_Graph):
    def __init__(self,graph_df:pd.DataFrame):
        super().__init__(graph_df)

    def multi_hop_neighbor_sampling(self,
            tar:torch.Tensor,
            query_time:int,
            n_neighbor:int,
            n_layer:int
        ):
        """
        Input:
            tar: [n_tar,]
            n_neighbor: maximum recent events per node
            n_layer: int
        Return:
            node: [n_node,]
            neighbor_ft: [n_node,n_neighbor,node_dim]
            neighbor_edge_ft: [n_node,n_neighbor,edge_dim]
            neighbor_t: [n_node,n_neighbor]
            neighbor_mask: [n_node,n_neighbor]
        """
        neighbor_ft_list=[]
        neighbor_edge_ft_list=[]
        neighbor_t_list=[]
        neighbor_mask_list=[]
        tar=tar.unique(sorted=True)
        seen_node_set=set(tar.tolist())
        node=tar
        query_tar=tar
        for _ in range(n_layer):
            query_t=torch.full_like(query_tar,query_time,dtype=torch.long,device=tar.device)
            temporal_neighbor=self.get_temporal_neighbor(
                tar=query_tar,
                tar_t=query_t,
                n_neighbor=n_neighbor,
                include_current=True
            )
            neighbor=temporal_neighbor["neighbor"] # [n_tar,n_neighbor]
            neighbor_edge=temporal_neighbor["neighbor_edge"] # [n_tar,n_neighbor]
            neighbor_t=temporal_neighbor["neighbor_t"] # [n_tar,n_neighbor]
            neighbor_mask=temporal_neighbor["neighbor_mask"] # [n_tar,n_neighbor]

            neighbor_ft_list.append(self.node_ft[neighbor])
            neighbor_edge_ft_list.append(self.edge_ft[neighbor_edge])
            neighbor_t_list.append(neighbor_t)
            neighbor_mask_list.append(neighbor_mask)

            # set next query_tar
            neighbor=neighbor[neighbor_mask] # masking 후 flatten
            query_tar=set(neighbor.tolist())-seen_node_set
            if not query_tar:
                break
            seen_node_set.update(query_tar)
            query_tar=tar.new_tensor(sorted(query_tar))

            # update final node
            node=torch.cat([node,query_tar],dim=0)

        # leaf node 처리
        n_queried=sum(mask.size(0) for mask in neighbor_mask_list)
        n_leaf=node.numel()-n_queried
        leaf_shape=(n_leaf,n_neighbor)
        neighbor_ft_list.append(self.node_ft.new_zeros((*leaf_shape,self.node_dim)))
        neighbor_edge_ft_list.append(self.edge_ft.new_zeros((*leaf_shape,self.edge_dim)))
        neighbor_t_list.append(tar.new_zeros(leaf_shape,dtype=torch.long))
        neighbor_mask_list.append(tar.new_zeros(leaf_shape,dtype=torch.bool))

        return {
            "node":node,
            "neighbor_ft":torch.cat(neighbor_ft_list,dim=0),
            "neighbor_edge_ft":torch.cat(neighbor_edge_ft_list,dim=0),
            "neighbor_t":torch.cat(neighbor_t_list,dim=0),
            "neighbor_mask":torch.cat(neighbor_mask_list,dim=0)
        }