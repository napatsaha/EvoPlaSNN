from typing import Literal, List, Tuple, Dict, Sequence
import numpy as np
from abc import ABC, abstractmethod
from numpy.typing import ArrayLike

from common.base import LearningRule, Parameter
# from snn.base import SynapseLayerProtocol
from common.base import LearningRule, SynapseLayerProtocol
# from lrule.utils import tile_array
from lrule.base import BaseLearningRule
from genome.genome import EvolvableLearningRule


class R_STDP_Rule(BaseLearningRule):
    """
    Reward-modulated STDP where the reward is multiplied with either one of the eligibility traces. 
    Meant to be used with update-condition = 'on-reward' or 'on-end'
    """

    def __init__(self, parameters = None, *, 
                 learning_rate: float = 1.0, learning_rate_thr: float = 0.1, threshold_agg_func: Literal["max", "min", "mean", "sum"] = "mean",
                trigger_condition: Literal["on-timestep", "on-step", "on-reward", "on-end"] = None,
                delta_weight: bool = False, delta_threshold: bool = False, delta_eligibility: bool = False,
                use_trace_pre: bool = False, use_trace_post: bool = False, use_spike_pre: bool = False, use_spike_post: bool = False,
                use_weights: bool = False, use_reward: bool = False, 
                use_eligibility: bool = False, use_eligibility_pre: bool = False, use_eligibility_post: bool = False, 
                use_eligibility_stdp: bool = False, use_eligibility_custom: bool = False,
                **kwargs):
        if sum([use_eligibility_pre, use_eligibility_post, use_eligibility_stdp, use_eligibility_custom]) > 1:
            raise ValueError("Only one type of eligibility trace can be specified.")

        super().__init__(
            learning_rate=learning_rate, 
            learning_rate_thr=learning_rate_thr,threshold_agg_func=threshold_agg_func, 
            trigger_condition=trigger_condition, 
            delta_weight=delta_weight, delta_threshold=delta_threshold, delta_eligibility=delta_eligibility,
            use_trace_pre=use_trace_pre, use_trace_post=use_trace_post, use_spike_pre=use_spike_pre, use_spike_post=use_spike_post,
            use_weights=use_weights, use_reward=use_reward,
            use_eligibility=use_eligibility, use_eligibility_pre=use_eligibility_pre, use_eligibility_post=use_eligibility_post,
            use_eligibility_stdp=use_eligibility_stdp, use_eligibility_custom=use_eligibility_custom,
            **kwargs
        )
        for inp in self.input_order:
            if inp not in ('use_eligibility_pre', 'use_eligibility_post', 'use_eligibility_stdp', 'use_eligibility_custom', 'reward'):
                raise AssertionError("STDP_Rule inputs must be from two of ('use_eligibility_pre', 'use_eligibility_post', 'use_eligibility_stdp', 'use_eligibility_custom', 'reward')" + \
                                     f"Got unsupported input {inp} in {self.input_order}")

    def forward(self, inp):
        reward = inp[:, 0]
        etrace = inp[:, 1]
        return reward * etrace
    
    @property
    def size(self):
        return None
    
    @property
    def parameters(self):
        return None


class STDP_Rule(BaseLearningRule, EvolvableLearningRule):
    """
    Unsupervised STDP_Rule that just depends on pre-/post- traces and spike presence. 
    Update-condition should be "on-timestep".
    """
    _new_specs = {
        "coef_ltp": dict(kind="real", length=1, dist="normal", dist_params=dict(loc=1, scale=1)),
        "coef_ltd": dict(kind="real", length=1, dist="normal", dist_params=dict(loc=-1, scale=1)),
    }
    default_gene_order = ()
    def __init__(self, *, 
                 parameters: ArrayLike = None, genes: List[Parameter] = None, 
                 genes_to_encode: List[Dict] | Dict[str, Dict] = None, gene_order: Sequence[str] = None, 
                 coef_ltp: float = 1.0, coef_ltd: float = -1.0, 
                 learning_rate: float = 1.0, learning_rate_thr: float = 0.1, threshold_agg_func: Literal["max", "min", "mean", "sum"] = "mean",
                trigger_condition: Literal["on-timestep", "on-step", "on-reward", "on-end"] = None,
                delta_weight: bool = False, delta_threshold: bool = False, delta_eligibility: bool = False,
                use_trace_pre: bool = False, use_trace_post: bool = False, use_spike_pre: bool = False, use_spike_post: bool = False,
                use_weights: bool = False, use_reward: bool = False, 
                use_eligibility: bool = False, use_eligibility_pre: bool = False, use_eligibility_post: bool = False, 
                use_eligibility_stdp: bool = False, use_eligibility_custom: bool = False,
                 **kwargs):
        self.coef_ltp = coef_ltp
        self.coef_ltd = coef_ltd

        BaseLearningRule.__init__(
            self,             
            learning_rate=learning_rate, 
            learning_rate_thr=learning_rate_thr,threshold_agg_func=threshold_agg_func, 
            trigger_condition=trigger_condition, 
            delta_weight=delta_weight, delta_threshold=delta_threshold, delta_eligibility=delta_eligibility,
            use_trace_pre=use_trace_pre, use_trace_post=use_trace_post, use_spike_pre=use_spike_pre, use_spike_post=use_spike_post,
            use_weights=use_weights, use_reward=use_reward,
            use_eligibility=use_eligibility, use_eligibility_pre=use_eligibility_pre, use_eligibility_post=use_eligibility_post,
            use_eligibility_stdp=use_eligibility_stdp, use_eligibility_custom=use_eligibility_custom,
            **kwargs)
        for inp in self.input_order:
            if inp not in ('trace_pre', 'trace_post', 'spike_pre', 'spike_post'):
                raise AssertionError("STDP_Rule inputs must be exactly ('trace_pre', 'trace_post', 'spike_pre', 'spike_post')" + \
                                     f"Got {self.input_order}")
        EvolvableLearningRule.__init__(self, parameters=parameters, genes=genes, genes_to_encode=genes_to_encode, gene_order=gene_order)


    def forward(self, inp: np.ndarray):
        spk_pre = inp[:, 2]
        spk_post = inp[:, 3]
        trace_pre = inp[:, 0]
        trace_post = inp[:, 1]
        dw = self.coef_ltp * spk_post * trace_pre + self.coef_ltd * spk_pre * trace_post
        return dw

    def _build_gene_specs(self):
        specs = super()._build_gene_specs()
        specs.update(self._new_specs)
        return specs

    def _apply_gene_values(self):
        super()._apply_gene_values()
        if self.contains_gene("coef_ltp"):
            self.coef_ltp = self.values.get("coef_ltp")
        if self.contains_gene("coef_ltd"):
            self.coef_ltd = self.values.get("coef_ltd")

    def __repr__(self):
        return f"STDP_Rule(learning_rate={self.learning_rate}, coef_ltp={self.coef_ltp}, coef_ltd={self.coef_ltd}, trigger_condition={self.trigger_condition})"

# class STDP_Rule(LearningRule):
#     """
#     This version of STDP using local variables is based on:
#     Morrison, A., Diesmann, M., & Gerstner, W. (2008). Phenomenological models of synaptic plasticity based on spike timing. 
#         Biological Cybernetics, 98(6), 459–478. https://doi.org/10.1007/s00422-008-0233-1

#     """
#     def __init__(self, mu = 0.0, lambd = 0.1, alpha = 1.0, *,
#                 #  w_min: float = 0.0, w_max: float = 1.0, clip_w: bool = True,
#                   condition: Literal["on-spike", "on-reward"] = "on-spike"):
#         super().__init__()
#         self.mu = mu
#         self.lambd = lambd
#         self.alpha = alpha
#         # self.tau_trace = tau_trace
#         # self.dt = dt
#         # self.w_min = w_min
#         # self.w_max = w_max
#         # self.clip_w = clip_w
#         assert condition in ("on-spike", "on-reward"), "Condition must be either 'on-spike' or 'on-reward'"
#         self.condition = condition

#     def F_neg(self, w):
#         return self.lambd * self.alpha * (w**self.mu)
    
#     def F_pos(self, w):
#         return self.lambd * (1 - w)**self.mu

#     def _stdp_update(self, w, spk_pre, spk_post, trace_pre, trace_post):
#         """
#         Update the weights based on the STDP rule.
#         """
#         # Compute the weight change
#         if spk_post.any():
#             # LTP = self.F_pos(w) * spk_post * trace_pre
#             LTP = np.where(spk_post, self.F_pos(w) * trace_pre, 0)
#         else:
#             LTP = 0
#         if spk_pre.any():
#             # LTD = self.F_neg(w) * spk_pre * trace_post
#             LTD = np.where(spk_pre, self.F_neg(w) * trace_post, 0)
#         else:
#             LTD = 0
#         delta_w = LTP - LTD

#         # delta_w = self.F_pos(w) * spk_post * trace_pre - self.F_neg(w) * spk_pre * trace_post
#         return delta_w
        
#     def update(self, synapse: 'SynapseLayerProtocol', reward=None) -> np.ndarray:

#         w = synapse.weights
#         w_shape = w.shape
#         # Create tiled version of traces and spikes
#         trace_pre, trace_post = tile_array(w_shape, synapse.pre_layer.get_trace(), synapse.post_layer.get_trace())
#         spk_pre, spk_post = tile_array(w_shape, synapse.pre_layer.spike, synapse.post_layer.spike)

#         dw = self._stdp_update(w, spk_pre, spk_post, trace_pre, trace_post)

#         if reward is not None:
#             dw = dw * reward


#         # Update the weights
#         # if self.condition == "on-spike":
#         #     return dw
#         # elif self.condition == "on-reward":
#         #     if reward is None:
#         #         return 0.0
#         #     else:
#         #         return dw * reward

#         # Clip the weights
#         # if self.clip_w:
#         #     w = np.clip(w, self.w_min, self.w_max)
#         return dw
    

# class R_STDP(LearningRule):
#     """
#     An STDP-Rule that only uses Reward and Eligibility Trace as inputs.
#     """
#     def __init__(self, learning_rate: float = 0.01, use_eligibility_pre: bool = True, use_eligibility_post: bool = False):
#         super().__init__()
#         self.learning_rate = learning_rate
#         self.use_eligibility_pre = use_eligibility_pre
#         self.use_eligibility_post = use_eligibility_post
#         self.delta_weight = True # For synapse.learning_rule.setter to register updating weights

#     def update(self, synapse: SynapseLayerProtocol, reward=None, always_return_tuple: bool = False) -> np.ndarray:
#         if reward is None:
#             reward = 1.0

#         # Get the eligibility trace
#         if self.use_eligibility_pre:
#             etrace_pre = synapse.eligibility_pre # shape: [N_pre, N_post]
#         else:
#             etrace_pre = 0.0

#         if self.use_eligibility_post:
#             etrace_post = synapse.eligibility_post # shape: [N_pre, N_post]
#         else:
#             etrace_post = 0.0

#         # Combine the eligibility traces
#         if self.use_eligibility_pre or self.use_eligibility_post:
#             etrace = etrace_pre - etrace_post
#         else:
#             etrace = 1.0

#         # Compute the weight change
#         dw = self.learning_rate * reward * etrace

#         if always_return_tuple:
#             return dw, None
#         else:
#             return dw