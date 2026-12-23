from copy import deepcopy
import itertools
from typing import Any, Callable, Dict, List, Sequence, Tuple
from importlib import import_module
import warnings
import yaml, sys

import numpy as np

from common.base import FitnessCollector, Solver, LearningRule

## HELPER FUNCTIONS

def solve_hidden(hidden_size) -> List[int]:
    if isinstance(hidden_size, list | np.ndarray | tuple):
        if len(hidden_size) == 0:
            return []
        else:
            return [int(h) for h in hidden_size if h > 0]
    elif isinstance(hidden_size, int | float):
        if hidden_size <= 0 or np.isnan(hidden_size):
            return []
        else:
            return [int(hidden_size)]
    elif hidden_size is None:
        return []
    else:
        raise ValueError("hidden_size must be an int, float, list of ints, or None")
    

def get_layer_size(inp, out, bias):
    return (inp + int(bias)) * out


def calculate_size(inp, hid, out, bias):
    s = 0
    hid = solve_hidden(hid)
    sizes = [inp] + hid + [out]
    for l in range(len(sizes) - 1):
        s += get_layer_size(sizes[l], sizes[l + 1], bias)
    return s

def safe_check_length(a, b) -> bool:
    """
    A safe way to check if the length of two objects are equal

    Args:
        a (Any): Object A
        b (Any): Object B

    Returns:
        bool: Whether or not the two objects have the same length
    """
    pass

def make_target_spikes(labels, num_classes=2):
    onehot = np.zeros((num_classes, len(labels)), dtype=np.int32)
    np.put_along_axis(onehot, np.array(labels).reshape((1, -1)), 1, axis=0)
    return onehot

def make_target_times(labels, num_clesses=2, buffer_length=10, max_value=None):
    if max_value is None:
        max_value = -buffer_length
    times = np.full((num_clesses, len(labels)), max_value)
    np.put_along_axis(times, np.array(labels).reshape((1, -1)), 0, axis=0)
    return times

def check_max_ties(array, axis=0):
    """
    Check if there are multiple maximum values in the array.
    Returns True if there are ties, False otherwise.
    """
    return np.sum(np.equal(array, np.max(array, axis=0)), axis=0) > 1


def compare_deep_dict(d1: dict, d2: dict, warn_missing_keys: bool = True):
    """
    Compare differences between two deep dictionaries. Fields which exist in one
    dict but not the other will be included but the value for that field left as None.
    Returns a nested dictionary with a tuple of values from each dictionary which are
    different.

    Args:
        d1 (dict): First nested dictionary
        d2 (dict): Second nested dictionary
        warn_missing_keys (bool, optional): Whether or not to issue a warning when
        encountering a field that exist in only one dict but not the other. Defaults to True.

    Raises:
        Warning: When a mismatched field between two dicts is encountered, if 
        warn_missing_keys is enabled

    Returns:
        Dict[str: Tuple]: A nested dictionary of differences
    """
    diffs = {}
    unique_keys = set([*d1.keys(), *d2.keys()])
    for key in unique_keys:
        item1 = d1.get(key, None)
        item2 = d2.get(key, None)
        if (key in d1.keys()) and (key in d2.keys()):
            # item1 = d1.get(key)
            # item2 = d2.get(key)
            is_dict1 = isinstance(item1, dict)
            is_dict2 = isinstance(item2, dict)
            if is_dict1 and is_dict2:
                is_diff = compare_deep_dict(item1, item2, warn_missing_keys=warn_missing_keys)
                if is_diff:
                    diffs[key] = is_diff
            elif (is_dict1 and not is_dict2) or (is_dict2 and not is_dict1):
                warnings.warn(f"Found key {key} common between two dictionaries, but Dict1 {is_dict1} while Dict2 {is_dict2}. Cannot handle such case.")
            else:
                if item1 == item2:
                    continue
                else:
                    diffs[key] = (item1, item2)
        elif (key in d1.keys()) and (key not in d2.keys()):
            if warn_missing_keys:
                warnings.warn(f"Found key: {key} in Dict1 but not in Dict2")
            diffs[key] = (item1, item2)
        elif (key not in d1.keys()) and (key in d2.keys()):
            if warn_missing_keys:
                warnings.warn(f"Found key: {key} in Dict2 but not in Dict1")
            diffs[key] = (item1, item2)
        else:
            raise Warning("Reached unsupported case where key not in either Dict1 or Dict2")
    return diffs

## Concerning Learning Rule

LRULE_INPUT_BOUNDS = {
    "trace_pre": (0, 1),
    "trace_post": (0, 1),
    "spike_pre": (0, 1),
    "spike_post": (0, 1),
    "weights": (-5, 5), 
    "reward": (-1, 1), 
    "eligibility_pre": (0, 1),
    "eligibility_post": (0, 1), 
    "eligibility_stdp": (-1, 1),
    "eligibility_custom": (-1, 1)
}

# Learning Rule Screening
def create_screening_test(name, **params) -> Tuple[Callable, str]:
    func = getattr(sys.modules[__name__], name)
    def new_func(rule):
        # To support composite LearningRule
        if rule.__class__.__name__ == "DualLearningRule":
            info = {}
            check = True
            # Internal Rule
            check_, info_ = func(rule.internal_rule, **{k: v if not isinstance(v, Sequence) else v[0] for k, v in params.items()})
            check = check and check_
            # info_["pass"] = check_
            info["internal"] = info_
            # External Rule
            check_, info_ = func(rule.external_rule, **{k: v if not isinstance(v, Sequence) else v[1] for k, v in params.items()})
            check = check and check_
            # info_["pass"] = check_
            info["external"] = info_
        else:
            check, info = func(rule, **params)
        # info["test_name"] = func.__name__
        return check, info
    return new_func, func.__name__


def check_minimum_active_inputs(rule: LearningRule, threshold: int) -> Tuple[bool, Dict[str, Any]]:
    """Check whether the number of active inputs being used by the learning rule reaches the minimum threshold.
    Returns True if number of active inputs is greater than or equal to threshold, otherwise return False.
    Currently only applies to CGP_Rule, where inputs are not gauranteed to be utililsed in the funciton."""
    cls_name = rule.__class__.__name__
    if cls_name not in ("CGP_Graph", "CGP_Rule"):
        warnings.warn(f"Cannot perform check on rules type {cls_name}, only on either `CGP_Rule` or `CGP_Graph`. Defaults to pass the check.")
        return True, {}
    active_inputs = rule.get_active_variable_inputs()
    # Result
    check = len(active_inputs) >= threshold
    info = {"pass": check, "n_active_inputs": len(active_inputs), "threshold": threshold, "expression": rule.expression}
    return check, info


def check_output_variability(rule: LearningRule, threshold: float, num_bins: int, bounds: Dict[str, Tuple] = None) -> Tuple[bool, Dict[str, Any]]:
    """
    Checks whether there is sufficient variation within output, given a range of input value combinations. (To prevent constants output)

    Returns True, if standard deviation of outputs is greater than threshold. Otherwise return False
    """
    # Construct inputs from range in bounds
    if bounds is None:
        bounds = {}
    bounds = [LRULE_INPUT_BOUNDS.get(inp) if inp not in bounds else bounds.get(inp) for inp in rule.input_order]
    expanded_inputs = [np.linspace(low, high, num_bins) for low, high in bounds]
    inp = np.array([*itertools.product(*expanded_inputs)])
    # Query Rules
    outp = rule.forward(inp)
    std = np.std(outp).round(4)
    # Result
    check = bool(std >= threshold)
    info = {"pass": check, "std": float(std), "threshold": threshold, "expression": rule.expression}
    return check, info


# Behaviour Characterisation (for Novelty Search)
def compute_lrule_bc(rule: LearningRule, inp: np.ndarray = None, normalise: bool = False, *,
                           num_bin=10, bounds=None) -> np.ndarray:
    assert isinstance(rule, LearningRule), "Currently only support Behaviour Characterisation for LearningRule"
    assert inp.ndim == 2
    assert inp.shape[1] == rule.input_size, "Second dimension of input arrays should have the same size as rule's inputs"

    if inp is None:
        if bounds is None:
            raise NotImplementedError(f"Auto-calculating Input Bounds from Rule alone is not yet supported")
        inp = make_input_grid(bounds, num_bin)

    bc = rule.forward(inp)
    if normalise:
        bc = assymetric_min_max_normalise(bc)
    return bc.flatten()


def make_bc_func(input_order, num_grid, normalise):
    bounds = [LRULE_INPUT_BOUNDS.get(var) for var in input_order]
    inp = make_input_grid(bounds, num_grid)

    def bc_func(rule):
        return compute_lrule_bc(rule, inp, normalise)
    
    return bc_func


def get_boundaries_for_lrule_inputs(simulator: 'SNNSimulator', input_var: str) -> Tuple[float, float]:
    # _supported_inputs = ("trace_pre", "trace_post", "weights", "reward", "eligibility_pre", "eligibility_post", "eligibility_stdp")
    _supported_inputs = LRULE_INPUT_BOUNDS.keys()
    assert input_var in _supported_inputs, f"Input variable needs to be one of {_supported_inputs}. Got {input_var}"
    min_, max_ = None, None
    try:
        if input_var == "reward":
            rlist = simulator.env.reward_list
            min_ = min(rlist)
            max_ = max(rlist)
        elif input_var == "weights":
            if simulator.network.synapse_layers[0].clip_weights:
                min_ = simulator.network.synapse_layers[0].weight_clip_min
                max_ = simulator.network.synapse_layers[0].weight_clip_max
            elif simulator.weight_recorder is not None:
                min_ = simulator.weight_recorder.values[0].min()
                max_ = simulator.weight_recorder.values[0].max()
        elif input_var == "eligibility_pre":
            min_ = 0
            if simulator.eligibility_pre_recorder is not None:
                max_ = simulator.eligibility_pre_recorder.values[0].max()
            else:
                max_ = simulator.network.synapse_layers[0].e_max
        elif input_var == "eligibility_post":
            min_ = 0
            if simulator.eligibility_post_recorder is not None:
                max_ = simulator.eligibility_post_recorder.values[0].max()
            else:
                max_ = simulator.network.synapse_layers[0].e_max
        elif input_var == "eligibility_stdp":
            if simulator.eligibility_stdp_recorder is not None:
                max_ = simulator.eligibility_stdp_recorder.values[0].max()
                min_ = simulator.eligibility_stdp_recorder.values[0].min()
            else:
                max_ = simulator.network.synapse_layers[0].e_max
                min_ = None
        else:
            raise NotImplementedError(f"Method for finding bounds for variable {input_var} not yet implemented.")
    except Exception as exc:
        warnings.warn(f"Could not find bounds for {input_var}. Using default min={min_}, max={max_}")
        warnings.warn(f"Got exception: {exc}")
    return min_, max_

# def assymetric_min_max_normalise(a, center=0):
#     upper_bound = np.max(a)
#     lower_bound = np.min(a)
#     upper_range = upper_bound - center
#     lower_range = center - lower_bound
#     return np.where(a >= center, (a - center) / upper_range, (a - center) / lower_range)

def assymetric_min_max_normalise(a, center=0):
    upper_bound = max(center, np.max(a))
    lower_bound = min(center, np.min(a))
    upper_range = upper_bound - center
    lower_range = center - lower_bound
    if upper_range > 0:
        a = np.where(a > center, (a - center) / upper_range, a)
    if lower_range > 0:
        a = np.where(a < center, (a - center) / lower_range, a)
    return a

def symetric_min_max_normalise(a, center=0):
    upper_bound = max(center, np.max(a))
    lower_bound = min(center, np.min(a))
    upper_range = upper_bound - center
    lower_range = center - lower_bound
    denom = max(upper_range, lower_range)
    if upper_range > 0:
        a = np.where(a > center, (a - center) / denom, a)
    if lower_range > 0:
        a = np.where(a < center, (a - center) / denom, a)
    return a

def make_input_grid(bounds, N):
    xii = [np.linspace(low, upp, N) for low, upp in bounds]
    xgrids = np.meshgrid(*xii)
    inp = np.concatenate([xi.reshape(-1, 1) for xi in xgrids], axis=-1)
    return inp


## Factory Methods

def _instantiate_from_params(params: dict, ref_dict: dict, id_fields = ("kind", "type", "name")):
    params = deepcopy(params)
    for field in id_fields:
        if field in params:
            obj_type = params.pop(field)
            break
    assert obj_type in ref_dict, f"Class type '{obj_type}' not found. Available options are: {ref_dict.keys()}"
    module_name, class_name = ref_dict.get(obj_type)
    module = import_module(module_name)
    cls_obj = getattr(module, class_name)
    inst = cls_obj(**params)
    return inst
    

ALGO_DICT = {
    "cma_es": ("evo.cma_es", "CMA_ES"),
    "pycma": ("evo.pycma_wrapper", "PyCMAWrapper"),
    "es": ("evo.es", "EvolutionStrategy"),
    # "simple": ("evo.es", "EvolutionStrategy"),
    "simple_ga": ("evo.ga", "GeneticAlgorithm"),
    "mu_plus_lambda": ("evo.mu_lambda", "MuPlusLambda"),
    "nslc": ("evo.novelty", "NSLC")
}


def create_solver(params: dict, **kwargs) -> Solver:
    params = deepcopy(params)
    if "type" in params:
        solver_type = params.pop("type")
    else:
        raise Warning("Solver type not provided. Using \'Simple ES\'")
    solver_type = solver_type.lower().replace("-", "_")
    module_name, class_name = ALGO_DICT.get(solver_type)
    module = import_module(module_name)
    obj_class = getattr(module, class_name)
    return obj_class(**params, **kwargs)


TYPE_DICT = {
    "dual": ("lrule.dual", "DualLearningRule"),
    "layered": ("lrule.dual", "LayeredRule"),
    "ann" : ("lrule.ann", "ANN_Rule"),
    "cgp" : ("lrule.cgp", "CGP_Rule"),
    "cgp_rule" : ("lrule.cgp", "CGP_Rule"),
    "graph" : ("lrule.cgp", "CGP_Graph"),
    "cgp_graph": ("lrule.cgp", "CGP_Graph"),
    "stdp" : ("lrule.stdp", "STDP_Rule"),
    "rstdp" : ("lrule.stdp", "R_STDP_Rule"),
    "small_poly" : ("lrule.polynomial", "SmallPolynomialRule"),
    "multiply": ("lrule.arithmetic", "MultiplyLearningRule"),
    "binned": ("lrule.binned", "BinnedInputsRule"),
    "true_poly": ("lrule.polynomial", "TruePolynomialRule")
}


def _get_lrule_class(lrule_type: str):
    lrule_type = str(lrule_type).lower().replace("-", "_")
    module_name, class_name = TYPE_DICT.get(lrule_type)
    module = import_module(module_name)
    rule_cls = getattr(module, class_name)
    return rule_cls


def create_learning_rule(type_: str = None, **kwargs) -> LearningRule:
    """
    Factory method for creating instance of a Learning Rule object, based on `type`
    """
    if type_ is None:
        if "type" in kwargs:
            type_ = kwargs.pop("type")
        elif "name" in kwargs:
            type_ = kwargs.pop("name")
        else:
            raise KeyError("\'type\' must be provided in params")
    rule_cls = _get_lrule_class(type_)
    if type_ == "dual" or type_ == "layered":
        instance = rule_cls.from_params(**kwargs)
    else:
        instance = rule_cls(**kwargs)
    return instance


# Fitness Collector

COLLECTOR_DICT = {
    "episodic": ("rl.collector", "EpisodeCollector"),
    "continuous": ("rl.collector", "ContinuousEnvCollector")
}

def create_collector(**kwargs) -> FitnessCollector:
    return _instantiate_from_params(kwargs, ref_dict=COLLECTOR_DICT)



# Environment
ENV_DICT = {
    "t-maze": ("rl.maze", "TMaze"),
    "adv-t-maze": ("rl.maze", "AdvTMaze"), 
    "donut-maze": ("rl.maze", "DonutMaze"), 
    "inverted-t": ("rl.maze", "InvertedTMaze"), 
    "random-maze": ("rl.maze", "RandomMaze"), 
    "custom-maze": ("rl.maze", "CustomMaze"), 
    "water-maze": ("rl.maze", "MorrisWaterMaze"), 
    "seasonal-obstacle-maze": ("rl.env2", "SeasonalObstacleGridMaze"), 
    "foraging-task": ("rl.env3", "BaseOpenMaze"),
    "seasonal-foraging-task": ("rl.env3", "SeasonalForagingMaze"),
}

def create_environment(**kwargs):
    return _instantiate_from_params(kwargs, ref_dict=ENV_DICT)


# Dictionary handling functions


def parse_config_overrides(overrides: list[str]) -> dict:
    """Parse key-value pairs for configuration overrides."""
    config_updates = {}
    for override in overrides:
        keys, value = override.split("=")
        keys = keys.split(".")
        current = config_updates
        for key in keys[:-1]:
            current = current.setdefault(key, {})
        current[keys[-1]] = yaml.safe_load(value)  # Convert value to appropriate type
    return config_updates


def update_dictionary(config: dict, overrides: dict) -> dict:
    """Update a configuration dictionary with overrides."""
    for key in overrides.keys():
        if key in config:
            if isinstance(config[key], dict) and isinstance(overrides[key], dict):
                config[key] = update_dictionary(config[key], overrides[key])
            else:
                config[key] = overrides[key]
        else:
            config[key] = overrides[key]

    return config




