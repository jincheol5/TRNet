import torch 
import torch.nn as nn

class NRM(nn.Module):
    def __init__(self,
            n_node:int,
            random_ft_dim:int=32,
            walk_len:int=5,
            time_decay_coef:float=0.0001
        ):
        super().__init__()
        self.n_node=n_node
        self.random_ft_dim=random_ft_dim
        self.walk_len=walk_len
        self.time_decay_coef=time_decay_coef
        self.register_buffer(
            "random_ft",
            torch.zeros((self.walk_len+1,self.n_node+1,self.random_ft_dim))
        ) # [W+1,N+1,R], W=walk_len, R=random_ft_dim
        self.register_buffer("last_t",torch.tensor(0,dtype=torch.long)) # scalar
        self.init_NRM()

    def init_NRM(self):
        """
        Node Representation Maintaining (NRM) 초기화.

        random_ft: [W+1,N+1,R]
            random_ft[0]: Gaussian random feature.
            random_ft[1:]: zero vector.
            random_ft[:,0,:]: padding node.
        last_t: scalar tensor
        """
        self.random_ft.zero_()
        self.random_ft[0,1:].normal_(mean=0.0,std=self.random_ft_dim**-0.5)
        self.random_ft[:,0,:].zero_()
        self.last_t.zero_()

    @torch.no_grad()
    def random_ft_propagation(self,
            src:torch.Tensor,
            dst:torch.Tensor,
            event_t:torch.Tensor
        ):
        """
        Node Representation Maintaining (NRM).

        TPNet 공식 Github의 batch update 방식을 따름.

        Input:
            src: [B,]
            dst: [B,]
            event_t: [B,]
        """
        ### Time Scale Correction
        next_t=event_t[-1]
        elapsed=next_t-self.last_t
        for hop in range(1,self.walk_len+1):
            time_correction_factor=torch.exp(-self.time_decay_coef*hop*elapsed)
            self.random_ft[hop].mul_(time_correction_factor)

        ### Time Decay Weight
        time_decay_weight=torch.exp(
            -self.time_decay_coef*(next_t-event_t)
        ).to(self.random_ft.dtype).unsqueeze(-1)

        ### Directed Random Feature Propagation
        # src -> dst 로만 random_ft 전파 
        for hop in range(self.walk_len,0,-1):
            dst_messages=(self.random_ft[hop-1][src]*time_decay_weight) # [B,R]
            self.random_ft[hop].scatter_add_(
                dim=0,
                index=dst[:,None].expand(-1,self.random_ft_dim),
                src=dst_messages
            )

        # ### Undirected Random Feature Propagation
        # for hop in range(self.walk_len,0,-1):
        #     src_messages=(self.random_ft[hop-1][dst]*time_decay_weight) # [B,R]
        #     dst_messages=(self.random_ft[hop-1][src]*time_decay_weight) # [B,R]
        #     self.random_ft[hop].scatter_add_(
        #         dim=0,
        #         index=src[:,None].expand(-1,self.random_ft_dim),
        #         src=src_messages
        #     )
        #     self.random_ft[hop].scatter_add_(
        #         dim=0,
        #         index=dst[:,None].expand(-1,self.random_ft_dim),
        #         src=dst_messages
        #     )

        ### Padding Node
        self.random_ft[:,0,:].zero_()

        ### Update Timestamp
        self.last_t.copy_(next_t)







