from typing import Literal, Sequence, List, Dict, Any

import numpy as np
from numpy.typing import ArrayLike

from common.base import Parameter
from lrule.base import BaseLearningRule
from genome.genome import EvolvableLearningRule


class BinnedInputsRule(BaseLearningRule, EvolvableLearningRule):
    """
    A decision-tree-based learning rule, where each input can be discretised into bins (controlled as a non-evolvable parameter).

    Each unique combination of bin index for each input result in a different output.

    Thus, the genome length (for the binned part, for now named 'vals' for lack of a better term) is the product of the number of bins across all inputs.

    Decision boundaries between bins can be specified with a series of cutoff values for each input (minimum 1 cutoff).
    E.g. if only one value 'a1' is specified, the bins would be '<a1' or '>a1'.

    For values which lie exactly on the boundary, the behaviour can be controlled by the 'side' argument: if `side='right'` the value
    will correspond to the bin on the right, and vice versa.

    """
    default_gene_order = ("vals")

    def __init__(self, bins: Sequence, vals: List[float] = None, side: Literal['left','right'] = 'right', *, 
                 parameters: ArrayLike = None, genes: List[Parameter] = None, 
                 genes_to_encode: List[Dict] | Dict[str, Dict] = None, gene_order: Sequence[str] = None, 
                 learning_rate = 1, learning_rate_thr = 0.1, threshold_agg_func = "mean", trigger_condition = None, 
                 delta_weight = False, delta_threshold = False, delta_eligibility = False, 
                 use_trace_pre = False, use_trace_post = False, use_spike_pre = False, use_spike_post = False, use_weights = False, use_reward = False, 
                 use_eligibility = False, use_eligibility_pre = False, use_eligibility_post = False, use_eligibility_stdp = False, use_eligibility_custom = False, 
                 **kwargs):
        BaseLearningRule.__init__(self, 
                                  learning_rate=learning_rate, learning_rate_thr=learning_rate_thr, 
                                  threshold_agg_func=threshold_agg_func, trigger_condition=trigger_condition, 
                                  delta_weight=delta_weight, delta_threshold=delta_threshold, delta_eligibility=delta_eligibility, 
                                  use_trace_pre=use_trace_pre, use_trace_post=use_trace_post, use_spike_pre=use_spike_pre, use_spike_post=use_spike_post, 
                                  use_weights=use_weights, use_reward=use_reward, 
                                  use_eligibility=use_eligibility, use_eligibility_pre=use_eligibility_pre, use_eligibility_post=use_eligibility_post, 
                                  use_eligibility_stdp=use_eligibility_stdp, use_eligibility_custom=use_eligibility_custom, **kwargs)
        assert len(bins) == self.input_size
        self._bins = [list(bn) if isinstance(bn, List | Sequence) else [bn] for bn in bins]
        self._dims = [len(bn)+1 for bn in self._bins]
        self._n = np.prod(self._dims)
        if vals is not None:
            assert len(vals) == self._n, f"Got length vals={len(vals)}, and combined n = {self._n}"
            self._vals = np.array(vals)
        else:
            self._vals = np.empty(self._n)
        self._side = side

        EvolvableLearningRule.__init__(self, parameters=parameters, genes=genes, genes_to_encode=genes_to_encode, gene_order=gene_order)

    def _build_gene_specs(self) -> Dict[str, Dict[str, Any]]:
        specs = super()._build_gene_specs()
        specs.update({
            "vals": dict(kind="real", length=self._n),
        })
        return specs

    def _apply_gene_values(self):
        super()._apply_gene_values()
        if self.contains_gene("vals"):
            self._vals = self._get_value("vals")

    def forward(self, inp: np.ndarray):
        ndim = inp.ndim
        assert ndim == 1 or ndim == 2, "Can only process if input is either of shape (input_size,) or (input_size, n_samples). " + f"Got ndim={ndim}"
        # transforming inputs into indices
        inp_idx = []
        for i in range(self.input_size):
            if ndim == 1:
                inp_i = inp[i]
            elif ndim == 2:
                inp_i = inp[:, i]
            else:
                raise RuntimeError(f"Invalid Dimension: {ndim}")
            bins_i = self._bins[i]
            idx = np.searchsorted(bins_i, inp_i, side=self._side)
            inp_idx.append(idx)
        # Concatenate inputs into one array
        if ndim == 1:
            inp_idx = np.array(inp_idx).reshape(1, -1)
        elif ndim == 2:
            inp_idx = np.stack(inp_idx, axis=1)
        else:
            raise RuntimeError(f"Invalid Dimension: {ndim}")
        

        # converting multi-indices into flat indices
        flat_idx = [np.ravel_multi_index(x, dims=self._dims) for x in inp_idx]

        # use the flat indices to extract values from vals
        outp = np.take(self._vals, flat_idx)

        return outp
    