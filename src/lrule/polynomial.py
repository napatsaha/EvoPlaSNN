"""
Polynomial-based, evolvable learning rule function based on pre-post spike dynamics

Based on 
Confavreux, B., Agnes, E. J., Zenke, F., Lillicrap, T., & Vogels, T. P. (2020). A meta-learning approach to (re)discover plasticity rules that carve a desired function into a neural network. Advances in Neural Information Processing Systems, 33, 16398–16408. https://doi.org/10.1101/2020.10.24.353409
Confavreux, B., Agnes, E. J., Zenke, F., Sprekeler, H., & Vogels, T. P. (2025). Balancing complexity, performance and plausibility to meta learn plasticity rules in recurrent spiking networks. PLOS Computational Biology, 21(4), e1012910. https://doi.org/10.1371/journal.pcbi.1012910

"""
import itertools
from typing import Literal, List, Tuple, Dict, Sequence

import numpy as np
from numpy.typing import ArrayLike

from common.base import LearningRule, Parameter
from lrule.base import BaseLearningRule
from genome.genome import EvolvableLearningRule


class SmallPolynomialRule(BaseLearningRule, EvolvableLearningRule):
    _new_specs = {
        "coefficients": dict(kind="real", length=4, dist="normal", dist_params=dict(loc=0, scale=1)),
    }
    default_gene_order = ("learning_rate", "tau_syn", "coefficients")

    def __init__(self, *, coefficients: np.ndarray | Sequence = None,
                parameters: ArrayLike = None, genes: List[Parameter] = None, 
                genes_to_encode: List[Dict] | Dict[str, Dict] = None, gene_order: Sequence[str] = None, 
                learning_rate: float = 1.0, learning_rate_thr: float = 0.1, threshold_agg_func: Literal["max", "min", "mean", "sum"] = "mean",
                trigger_condition: Literal["on-timestep", "on-step", "on-reward", "on-end"] = None,
                delta_weight: bool = False, delta_threshold: bool = False, delta_eligibility: bool = False,
                use_trace_pre: bool = False, use_trace_post: bool = False, use_spike_pre: bool = False, use_spike_post: bool = False,
                use_weights: bool = False, use_reward: bool = False, 
                use_eligibility: bool = False, use_eligibility_pre: bool = False, use_eligibility_post: bool = False, 
                use_eligibility_stdp: bool = False, use_eligibility_custom: bool = False,
                **kwargs
        ):
        if sum([bool(delta_weight), bool(delta_threshold), bool(delta_eligibility)]) != 1:
            raise ValueError("Only one output must be specified")

        # TODO: Verify the right use_* arguments are passed

        # Read coefficients if supplied
        if coefficients is not None:
            assert len(coefficients) == 4, "Small Polynomial Rule only accept exactly 4 coefficients"
            self.coefficients = np.array(coefficients, dtype=np.float64)

        BaseLearningRule.__init__(self, learning_rate=learning_rate, learning_rate_thr=learning_rate_thr, threshold_agg_func=threshold_agg_func, 
                                delta_weight=delta_weight, delta_threshold=delta_threshold, delta_eligibility=delta_eligibility,
                                use_trace_pre=use_trace_pre, use_trace_post=use_trace_post, use_spike_pre=use_spike_pre, use_spike_post=use_spike_post,
                                use_weights=use_weights, use_reward=use_reward, 
                                use_eligibility=use_eligibility, use_eligibility_pre=use_eligibility_pre, 
                                use_eligibility_post=use_eligibility_post, use_eligibility_stdp=use_eligibility_stdp, use_eligibility_custom=use_eligibility_custom,
                                **kwargs)

        EvolvableLearningRule.__init__(self, parameters=parameters, genes=genes, genes_to_encode=genes_to_encode, gene_order=gene_order)

        

    def _build_gene_specs(self):
        specs = super()._build_gene_specs()
        specs.update(self._new_specs)
        return specs

    def _apply_gene_values(self):
        super()._apply_gene_values()
        if self.contains_gene("coefficients"):
            self.coefficients = self.values.get("coefficients")

    def forward(self, inp: np.ndarray) -> np.ndarray:
        spk_pre = inp[:, 2]
        spk_post = inp[:, 3]
        trace_pre = inp[:, 0]
        trace_post = inp[:, 1]
        coefs = self.coefficients
        dw = coefs[0] * spk_pre + coefs[1] * spk_post + coefs[2] * spk_post * trace_pre + coefs[3] * spk_pre * trace_post
        return dw

    @property
    def encode_coefficients(self) -> bool:
        return "coefficients" in self._gene_order


class TruePolynomialRule(BaseLearningRule, EvolvableLearningRule):
    def __init__(self, *, coefficients: np.ndarray | Sequence = None,
                parameters: ArrayLike = None, genes: List[Parameter] = None, 
                genes_to_encode: List[Dict] | Dict[str, Dict] = None, gene_order: Sequence[str] = None, 
                learning_rate: float = 1.0, learning_rate_thr: float = 0.1, threshold_agg_func: Literal["max", "min", "mean", "sum"] = "mean",
                trigger_condition: Literal["on-timestep", "on-step", "on-reward", "on-end"] = None,
                delta_weight: bool = False, delta_threshold: bool = False, delta_eligibility: bool = False,
                use_trace_pre: bool = False, use_trace_post: bool = False, use_spike_pre: bool = False, use_spike_post: bool = False,
                use_weights: bool = False, use_reward: bool = False, 
                use_eligibility: bool = False, use_eligibility_pre: bool = False, use_eligibility_post: bool = False, 
                use_eligibility_stdp: bool = False, use_eligibility_custom: bool = False,
                **kwargs):
        super().__init__(learning_rate=learning_rate, learning_rate_thr=learning_rate_thr, 
                         threshold_agg_func=threshold_agg_func, trigger_condition=trigger_condition, 
                         delta_weight=delta_weight, delta_threshold=delta_threshold, delta_eligibility=delta_eligibility, 
                         use_trace_pre=use_trace_pre, use_trace_post=use_trace_post, use_spike_pre=use_spike_pre, use_spike_post=use_spike_post, 
                         use_weights=use_weights, use_reward=use_reward, use_eligibility=use_eligibility, use_eligibility_pre=use_eligibility_pre, 
                         use_eligibility_post=use_eligibility_post, use_eligibility_stdp=use_eligibility_stdp, use_eligibility_custom=use_eligibility_custom, 
                         **kwargs)
        self.terms = [comb for n in range(0, self.input_size+1) for comb in itertools.combinations(range(self.input_size), n) ]
        self._n_terms = len(self.terms)

        self._coefficients = None
        if coefficients is not None:
            assert len(coefficients) == self._n_terms, f"Invalid length of coefficients. Got {len(coefficients)}. Must be {self._n_terms}"
            self._coefficients = np.array(coefficients).reshape(1, self._n_terms)

        EvolvableLearningRule.__init__(self, parameters=parameters, genes=genes, genes_to_encode=genes_to_encode, gene_order=gene_order)


    def _build_gene_specs(self):
        specs = super()._build_gene_specs()
        specs.update({
            "coefficients": dict(kind="real", length=self._n_terms, dist="normal", dist_params=dict(loc=0, scale=1)),
        })
        return specs

    def _apply_gene_values(self):
        super()._apply_gene_values()
        if self.contains_gene("coefficients"):
            self._coefficients = self.values.get("coefficients")


    def forward(self, inp: np.ndarray):
        if not isinstance(inp, np.ndarray):
            inp = np.array(inp, dtype=np.float32)

        # Ensure consistent dimensions
        if inp.ndim == 1:
            assert len(inp) == self.input_size
            inp = inp.reshape(1, -1)
        elif inp.ndim == 2:
            assert inp.shape[1] == self.input_size
            pass
        else:
            raise ValueError("Invalid input dimension. Must be either 1-dim (input_size, ) or 2-dim (sample_size, input_size)" + \
                             f"Got input shape: {inp.shape}")

        # Extract input info
        n_sampl = inp.shape[0]
        # Empty container
        prods = np.zeros((self._n_terms, n_sampl))

        for i, xi in enumerate(self.terms):
            xs = np.take(inp, xi, axis=1)
            prd = np.prod(xs, axis=1)
            prods[i, :] = prd

        return np.squeeze(self._coefficients @ prods)

    