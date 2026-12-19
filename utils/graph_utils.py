import numpy as np
import torch
from typing import Any
from tqdm import tqdm
from torch.utils.data import DataLoader

class GraphAlgorithm:
    @staticmethod
    def compute_shortest_hop_TP(
            eventstream:list[tuple],
            n_node:int,
            gamma_table:np.ndarray|None=None,
            backup_state:dict|None=None,
        )->tuple[np.ndarray,dict]:
        """
        Shortest Hop Temporal Path.

        < Gamma Table >
        gamma_table: [N+1,N+1,4], 마지막 차원=(TR,hop,first_t,last_t)
        gamma_table[src,dst]=[TR,hop,first_t,last_t] 는 노드 src에서 노드 dst 까지의 최단 Temporal Path 정보를 의미

        < Backup State >
        동일 timestamp에서 노드의 경로 정보가 갱신되기 이전 상태를 백업하는 자료구조
        저장 규칙:
        - Timestamp가 변경되면 모든 백업을 삭제합니다.
        - 동일 timestamp에서는 각 Destination 노드의 상태를 최초 한 번만 백업합니다.

        backup_state:{
            "last_t": None,
            "prev_state": {}
        }
        last_t: 현재 처리 중인 이벤트의 timestamp
        previous: 현재 timestamp에서 갱신되기 이전의 노드별 경로 정보

        """
        INF=np.iinfo(np.int64).max

        ### Initialize Gamma Table
        if gamma_table is None:
            gamma_table=np.zeros((n_node+1,n_node+1,4),dtype=np.int64)
            gamma_table[:,:,1:]=INF

            # Self Reachability
            idx=np.arange(1,n_node+1)
            gamma_table[idx,idx]=[1,0,-1,-1]

        ### Initialize Path State
        if backup_state is None:
            backup_state={}

        backup_state.setdefault("last_t",None)
        backup_state.setdefault("prev_state",{})
        prev_state=backup_state["prev_state"]

        ### Compute Temporal Reachability
        for src,dst,t in eventstream:

            # Timestamp 변경 시 이전 상태 제거
            if backup_state["last_t"]!=t:
                prev_state.clear()
                backup_state["last_t"]=t

            # dst의 갱신 이전 상태 저장 
            if dst not in prev_state: # 동일 timestamp에서 같은 dst들이 등장하는 경우 최초의 갱신 상태만 유지
                prev_state[dst]=gamma_table[1:,dst].copy()

            # src와 dst의 경로 정보
            src_state=prev_state.get(src,gamma_table[1:,src])
            dst_state=gamma_table[1:,dst]

            # 유효한 경로 확인
            valid=((src_state[:,0]==1)&((src_state[:,1]==0)|(src_state[:,3]<t)))

            # 새로운 경로가 더 짧은 경우: src까지 도달한 기존 경로에 새로운 Edge를 하나 추가했을 때 dst까지의 기존 경로보다 짧은지를 확인
            # default hop=INF 이기 떄문에 src_state[:, 1] + 1 < dst_state[:, 1] 대신 수학적으로 동일한 식 사용
            update=valid&(src_state[:,1]<dst_state[:,1]-1) 

            # 경로 갱신
            dst_state[update,0]=1
            dst_state[update,1]=src_state[update,1]+1
            dst_state[update,2]=np.where(src_state[update,1]==0,t,src_state[update,2])
            dst_state[update,3]=t
        return gamma_table,backup_state

class GraphUtils:
    @staticmethod
    def convert_batch_to_eventstream(
            src:torch.Tensor,
            dst:torch.Tensor,
            event_t:torch.Tensor
        )->list[tuple[int,int,int]]:
        """
        Convert a batch to undirected events, preserving input order.
        """
        eventstream=[]
        for source,destination,timestamp in zip(src.tolist(),dst.tolist(),event_t.tolist()):
            source=int(source)
            destination=int(destination)
            timestamp=int(timestamp)
            eventstream.append((source,destination,timestamp))
            eventstream.append((destination,source,timestamp))
        return eventstream

    @staticmethod
    def get_TR_result(
            n_node:int,
            graph_loader:DataLoader,
            gamma_table:np.ndarray|None=None,
            backup_state:dict|None=None
        )->dict[str,Any]:
        """
        Input:
            n_node
            graph_loader
            gamma_table
            backup_state
        Return:
            TR_result: dict
                label: [batch_seq_len,N+1,N+1], boolean tensor
                hop: [batch_seq_len,N+1,N+1], int16 tensor
                first_t: [batch_seq_len,N+1,N+1], int32 tensor
                last_t: [batch_seq_len,N+1,N+1], int32 tensor
            gamma_table
            backup_state 
        """
        shape=(len(graph_loader),n_node+1,n_node+1)
        TR_label=np.zeros(shape,dtype=np.bool_)
        TR_hop=np.zeros(shape,dtype=np.int16)
        TR_first_t=np.zeros(shape,dtype=np.int64)
        TR_last_t=np.zeros(shape,dtype=np.int64)
        for seq_idx,(src,dst,event_t,_) in enumerate(tqdm(graph_loader,desc="Compute TR result tensor...")):
            eventstream=GraphUtils.convert_batch_to_eventstream(src=src,dst=dst,event_t=event_t)
            gamma_table,backup_state=GraphAlgorithm.compute_shortest_hop_TP(
                eventstream=eventstream,
                n_node=n_node,
                gamma_table=gamma_table,
                backup_state=backup_state
            )
            reachable=gamma_table[...,0]==1
            TR_label[seq_idx]=reachable
            TR_hop[seq_idx][reachable]=gamma_table[...,1][reachable]
            TR_first_t[seq_idx][reachable]=gamma_table[...,2][reachable]
            TR_last_t[seq_idx][reachable]=gamma_table[...,3][reachable]

        return {
            "TR_result":{
                "label":torch.from_numpy(TR_label),
                "hop":torch.from_numpy(TR_hop),
                "first_t":torch.from_numpy(TR_first_t),
                "last_t":torch.from_numpy(TR_last_t),
            },
            "gamma_table":gamma_table,
            "backup_state":backup_state
        }
