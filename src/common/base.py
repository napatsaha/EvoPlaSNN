from abc import ABC, abstractmethod
import abc
import numpy as np
from numpy.typing import ArrayLike

from typing import Any, Literal, Protocol, List, Sequence, Tuple, Dict, Type, Union, runtime_checkable, NamedTuple


# Genome and Learning Rules

class Genome(ABC):
    """
    Base class to allow for genetic-related operations in evolutionary Solver.
    """
    def __init__(self, parameters: np.ndarray = None, **kwargs):
        """
        Args:
            parameters (np.ndarray, optional): Set genome values to Genome. If None, will sample randomly. Defaults to None.
        """

    @abstractmethod
    def mutate(self, rate: float, scale: float, method: str, **kwargs) -> 'Genome':
        """
        Create a modified copy of itself

        Args:
            rate (float): mutation rate
        """

    @abstractmethod
    def crossover(self, other: 'Genome', rate: float) -> 'Genome' | List['Parameter']:
        """
        Crossover between two Genomes
        """

    @abstractmethod
    def get_bounds(self) -> Tuple[List, List]:
        """
        Return lower and upper boundaries of each gene position.
        """

    @abstractmethod
    def get_gene_dtypes(self) -> List[Type]:
        """
        Return the dtype of each gene position as a list.
        """

    @property
    @abstractmethod
    def parameters(self) -> np.ndarray:
        """
        Returns a 1D genetic blueprint of the genome
        """
        # return self._parameters 

    @property
    @abstractmethod
    def size(self) -> int:
        """
        Returns the number of parameters that exists in the genome
        """
        # return len(self._parameters)

    # def __repr__(self) -> str:
        # return f"Genome({self.parameters})"


class Parameter(ABC):
    """
    A Parameter (aka Gene) is a component of a Genome with specific value type, bounds and distribution.
    """
    length: int
    value: np.typing.ArrayLike
    name: str

    @abstractmethod
    def mutate(self, flags: bool | List | ArrayLike, method: Literal["resample", "perturb"], scale: float) -> 'Parameter':
        """
        Mutate and create a modified Paramter with the same distribution and bounds

        Args:
            flags (bool | List | ArrayLike): an array of boolean flags to determine which location of gene
            to modify. (Must have same length as `Parameter.length`). If a scalar boolean value is passed through,
            the entire length of Paramter will be affected altogether.

        Returns:
            Parameter: new Paramter
        """
    
    @abstractmethod
    def crossover(self, other: 'Parameter', flags: bool | List | ArrayLike) -> 'Parameter':
        """
        Perform a point crossover with another Parameter given an array of flags where crossover should occur.

        Args:
            other (Parameter): The other Parameter
            flags (bool | List | ArrayLike): where to recombine the genes

        Returns:
            Parameter: New recombined Parameter
        """

    @abstractmethod
    def get_value(self) -> Any:
        """
        Extract value represented by this gene (This may be different from value encoded in genome)
        """
        
    @abstractmethod
    def copy(self) -> 'Parameter':
        """
        Make a copy of this gene
        """
    
    @abstractmethod
    def to_dict(self) -> 'Dict':
        """
        Return attributes required as kwargs to recreate this Parameter during init
        """

    def get_lower_bounds(self) -> List[int | float]:
        """
        Return a list of lower bounds of the same length as gene's length. For gene position with no bound, will return 'None'.
        """

    def get_upper_bounds(self) -> List[int | float]:
        """
        Return a list of upper bounds of the same length as gene's length. For gene position with no bound, will return 'None'.
        """

    def get_dtype(self) -> Type:
        """
        Return dtype of gene Parameter.
        """
        

class LearningRule(ABC):
    """
    Abstract base class for learning rules.
    """
    parameters: np.ndarray | List
    input_size: int
    output_size: int
    input_order: Sequence
    trigger_condition: Literal["on-timestep", "on-step", "on-reward", "on-end"]
    
    def __init__(self):
        pass

    @abstractmethod
    def update(self, synapse: 'SynapseLayerProtocol', reward: float, always_return_tuple: bool) -> Union[np.ndarray, Tuple]:
        """
        Update the synaptic weights based on the learning rule, given a Synapse layer and reward

        Args:
            synapse (SynapseLayerProtocol): Synapse Layer which contains all necessary information for the LearningRule
                to extract inputs from
            reward (float): The only global input needed for the LearningRule
            always_return_tuple (bool): If True, output will be Tuple of (delta_weight, delta_threshold)

        Returns:
            Union[np.ndarray, Tuple]: If `always_return_tuple=False` will only return either delta_weight or delta_threshold.
                Otherwise will return both as a tuple
        """
        raise NotImplementedError()

    @abstractmethod
    def forward(self, inp: np.ndarray) -> np.ndarray:
        """
        Calculate outputs of a rule's inner function (not necessarily the same as update)

        Args:
            inp (np.ndarray): Inputs (Must be compatible with Learning Rule's input_size)

        Returns:
            np.ndarray: Output array
        """

    def check_trigger(self, info: Dict[str, bool]) -> bool:
        """
        Check whether the rule should be triggered before an update, by passing in a dictionary of boolean values for each of the flags:
        ("on_timestep", "on_step", "on_reward", "on_end"). 

        Depending on the LearningRule trigger_condition, this method will compare the current flags to tell you whether the rule's update should be
        called or not

        Args:
            info (Dict[str, bool]): Dictionary that should have boolean for each key: ("on_timestep", "on_step", "on_reward", "on_end")

        Returns:
            bool: Whether this rule should be triggered
        """
        if self.trigger_condition == "on-timestep" and info.get("on_timestep", False):
            return True
        elif self.trigger_condition == "on-step" and info.get("on_step", False):
            return True 
        elif self.trigger_condition == "on-reward" and info.get("on_reward", False):
            return True
        elif self.trigger_condition == "on-end" and info.get("on_end", False):
            return True
        else:
            return False


class EvolvableRuleProtocol(Genome):
    size: int
    parameters: np.ndarray
    gene_order: List[str]
    genes_to_encode: Dict[str, Dict[str, Any]]
    genes: List['Parameter']
    values: Dict[str, ArrayLike]

    def contains_gene(self, gene_name: str) -> bool:
        """
        Check whether this rule is encoding a certain gene in its genome
        """

    def get_bounds(self) -> Tuple[List, List]:
        """
        Returns (lower, upper) boundaries of each genome location.
        """

    def copy(self) -> 'EvolvableRuleProtocol':
        """
        Returns a copy of self with identical but unlinked genes and parameters.
        """

    def mutate(self, rate, scale, method, **kwargs) -> 'EvolvableRuleProtocol':
        return super().mutate(rate, scale, method, **kwargs)

    def crossover(self, other, rate) -> 'EvolvableRuleProtocol':
        return super().crossover(other, rate)


# SNN Components

class NeuronLayerProtocol(Protocol):
    """
    Protocol class for NeuronLayer.
    Defines the public attributes and methods with their descriptions.
    """

    size: int
    dt: float
    membrane: np.ndarray
    spike: np.ndarray
    tssp: np.ndarray
    _trace: np.ndarray

    def __init__(self, size: int, *, tau_mem: float, tau_trace: float, dt: float, threshold: float,
                 wta: bool, membrane_start: float, reset_mechanism: Literal["zero", "subtract"],
                 trace_amp: float, trace_type: Literal["dx1", "dx2", "dx3"]) -> None:
        """
        Initialize the neuron layer with the given parameters.
        """
        pass

    def reset(self) -> None:
        """
        Reset the neuron layer state, including membrane potential, spike status, time since last spike, and trace.
        """
        pass

    def forward(self, input_current: np.ndarray) -> np.ndarray:
        """
        Update the neuron layer state based on the input current and time step.
        Returns the spike status as an array.
        """
        pass

    def get_trace(self) -> np.ndarray:
        """
        Return the trace of the neuron layer, which decays since the last spike.
        """
        pass

    def update_thresholds(self, delta_thr: np.ndarray):
        """
        Update the firing thresholds of the neurons by adding delta_thr.
        """
        pass


class SynapseLayerProtocol(Protocol):
    """
    Protocol abstract class for SynapseLayer.
    Defines the method and attribute names along with their descriptions.
    """

    pre_layer: NeuronLayerProtocol
    post_layer: NeuronLayerProtocol
    learning_rule: LearningRule

    def __init__(self, pre_layer: NeuronLayerProtocol, post_layer: NeuronLayerProtocol, *,
                 learning_rule: LearningRule, eligibility_trace: bool, tau_syn: float, dt: float,
                 weight_init: str, weight_init_params: dict, weight_min: float, weight_max: float,
                 clip_weights: bool, normalise_weights: bool, normalise_method: Literal["sum", "L2", "P"],
                 normalise_params: dict) -> None:
        """
        Initialize the SynapseLayer with the given parameters.
        """
        pass

    def forward(self, spike_input: np.ndarray) -> np.ndarray:
        """
        Compute the output current to the next neuron layer given a spike current input from the previous neuron layer.
        """
        pass

    def apply_learning_rule(self, reward: float | None) -> None:
        """
        Update the synaptic weights based on the learning rule.
        """
        pass

    def apply_external_rule(self, reward: float = None, trigger_info: Dict[str, bool] = None) -> None:
        """
        Apply the currently stored External Learning Rule to the synapse.
        (Usually triggered on reward, on episode done, or on episode step.
        Will usually make changes to synapse's weights)
        """

    def apply_internal_rule(self, reward: float = None, trigger_info: Dict[str, bool] = None) -> None:
        """
        Apply the currently stored Internal Learning Rule to the synapse. 
        (Usually triggered every timestep, and make changes to synapse's custom eligibility trace, or weights)
        """

    def reset(self) -> None:
        """
        Reset the synaptic weights to their initial state.
        """
        pass

    def update_traces(self) -> None:
        """
        Update pre- and post-synaptic traces, if enabled
        """

    def update_eligibility_trace(self) -> None:
        """
        Update the eligibility trace based on the pre and post neuron layer spikes.
        """
        pass

    def get_pre_trace(self, flatten: bool) -> np.ndarray | None:
        """
        Return Pre-synaptic Trace calculated by the synapse layer if `pre_trace` is enabled. 
        Otherwise, return neuronal trace of pre-synaptic layer if enabled. Otherwise, return None.

        Args:
            flatten (bool, optional): If True, return a flattened array of size pre-layer. 
                Otherwise, returns an expanded array of synapse layer size. Defaults to False.

        Returns:
            np.ndarray | None: Pre-synaptic trace, either of shape (pre-size, ) if flattened, or (pre-size, post-size) if not.
        """

    def get_post_trace(self, flatten: bool) -> np.ndarray | None:
        """
        Returns Post-synaptic trace calculated by the synapse layer if `post_trace` is enabled. 
        Otherwise, return neuronal trace of post-layer if enabled.
        Otherwise return None.

        Args:
            flatten (bool, optional): Whether to return as a flat array the shape of post-layer (True),
                or as the shape synapse layer (pre, post). Defaults to False.

        Returns:
            np.ndarray | None: Post-synaptic trace, either of shape (post-size, ) if flattened, or (pre-size, post-size) if not.
        """

    @property
    def weights(self) -> np.ndarray:
        """
        Synaptic efficacy / strength

        Returns:
            np.ndarray: Array of shape (pre-size, post-size)
        """

    @property
    def w_min(self) -> float:
        """
        Lower bound for weight values. Only applicable if `clip_weights=True`. If unbounded, will be `-np.inf`
        """

    @property
    def w_max(self) -> float:
        """
        Upper bound for weight values. Only applicable if `clip_weights=True`. If unbounded, will be `np.inf`
        """

    @property
    def w_range(self) -> float:
        """
        Range between lower and upper bounds for weight values. If any direction is unbounded, range will be `np.inf`.  
        Can be used to set `w_max` if `w_min` is defined.
        """

    @property
    def tau_syn(self) -> float:
        """
        Time constant used for all types of eligibility trace
        """

    @property
    def tau_pre(self) -> float:
        """
        Time constant used for pre-synaptic trace
        """

    @property
    def tau_post(self) -> float:
        """
        Time constant used for post-synaptic trace
        """

    @property
    def e_min(self) -> float:
        """
        Lower bound for eligibility trace. If unbounded, will be `-np.inf`
        """

    @property
    def e_max(self) -> float:
        """
        Upper bound for eligibility trace. If unbounded, will be `np.inf`
        """

    @property
    def e_range(self) -> float:
        """
        Range between lower and upper bounds for eligibility trace. If any direction is unbounded, range will be `np.inf`.  
        Can be used to set `e_max` if `e_min` is defined.
        """

    @property
    def eligibility_pre(self) -> np.ndarray | None:
        """
        Calculate and return the Pre-before-Post eligibility trace if it is being used, otherwise return None.
        Decay affected by `tau_syn`.
        """

    @property
    def eligibility_post(self) -> np.ndarray | None:
        """
        Calculate and return the Post-before-Pre eligibility trace if it is being used, otherwise return None.
        Decay affected by `tau_syn`.
        """
        
    @property
    def eligibility_stdp(self) -> np.ndarray | None:
        """
        Calculate and return the combined STDP eligibility trace if it is being used, otherwise return None.
        Decay affected by `tau_syn`.
        """

    @property
    def eligibility_custom(self) -> np.ndarray | None:
        """
        Custom type of eligibility traces which is changeable only via learning rule's update when `delta_eligibility` is on.
        Decay affected by `tau_syn`.
        """


# TODO: Add methods and attributes of SNN
class SNNProtocol(Protocol):
    """
    Spiking Neural Network Protocol
    """


# Simulation components

# TODO: Add methods and attributes of SNNSimulator
class SimulatorProtocol(Protocol):
    """
    SNN Simulator Protocol

    Contains SNN, environment, etc
    """

    network: Any # Will fix later
    environment: Any # Will fix later


class FitnessCollector(Protocol):
    """Previously called RewardCollect, now has its own protocol setup"""
    records: List[NamedTuple]
    episodic: bool
    fitness_type: str
    fitness_agg_func: str
    fitness_collect_period: str
    minimise: bool
    best_fitness: float
    worst_fitness: float

    @abstractmethod
    def collect(self, **kwargs):
        """
        Record information
        """
    @abstractmethod
    def reset(self):
        """
        Reset the collector's history.
        """
    @abstractmethod
    def soft_reset(self):
        """
        Reset after a training phase. Behaviour depends on `fitness_on_eval_only`
        """
    @abstractmethod
    def get_timestamps(self, t_cutoff: int = None, eps_cutoff: int = None) -> list[int]:
        """
        Return timestamp of each entry in the record
        """ 
    @abstractmethod
    def get_explorations(self, t_cutoff: int = None, eps_cutoff: int = None) -> list[float]:
        """
        Return exploration values of each entry in the record
        """
    @abstractmethod
    def get_intermediate_fitness(self, collect_only: bool = True, t_cutoff: int = None, eps_cutoff: int = None) -> List[float]:
        """
        Return fitness value separately for each entry in the record

        Args:
            collect_only (bool, optional): Whether to only return entries where `collect` tags is True. Defaults to True.
            t_cutoff (int, optional): Whether to only return entries where `t > t_cutoff`. Defaults to None.
            eps_cutoff (int, optional): Whether to only return entries where `eps > eps_cutoff`. Defaults to None.

        Returns:
            List[float]: _description_
        """
    @abstractmethod
    def get_fitness(self, t_cutoff: int = None, eps_cutoff: int = None) -> float:
        """
        Aggregate intermediate fitness into a single fitness value

        Args:
            t_cutoff (int, optional): Whether to only return entries where `t > t_cutoff`. Defaults to None.
            eps_cutoff (int, optional): Whether to only return entries where `eps > eps_cutoff`. Defaults to None.

        Returns:
            float: fitness value
        """

# Environment components

@runtime_checkable
class SeasonalEnvProtocol(Protocol):
    def change_season(self, season_count: int) -> int:
        """
        Change season of the environment, based on a season counter passed in. The final season to be landed on depends on the
        season count, the starting season and total number of season.

        If it is determined the season to be changed to is the same as the current season, then nothing is performed.

        Args:
            season_count (int): external counter for season

        Returns:
            int: season_idx, i.e. which season (based on internal environment order) it is currently on
        """
        pass

    def reset_season(self) -> int:
        """
        Reset any internal representations of season (as if just re-init the environment). Should be called at the beginning of simulation.

        Warning: external season_count should also be reset to 0, to avoid non-syncing.

        Returns:
            int: season_idx, index of current season
        """
        pass

    @property
    def n_seasons(self) -> int:
        """
        Total number of unique available seasons.
        """
        pass


# Evolutionary Algorithm components

class Solver(Protocol):
    """
    Base solver for all Evolutionary Algorithms.
    """
    popsize: int
    minimise: bool
    all_time_best_idx: Tuple[int, int]
    def __init__(self, popsize: int):
        pass

    def ask(self) -> List:
        """
        Returns and records (internally) a set of solutions.
        """
        raise NotImplementedError("ask method must be implemented by subclasses.")

    def tell(self, fitnesses: List):
        """
        Informs current solutions with evaluted fitnesses.
        """
        raise NotImplementedError("tell method must be implemented by subclasses.")

    def result(self) -> Tuple['Genome', float, bool]:
        """
        Returns the best solution and its fitness in this generation, and whether all-time fitness has improved.
        """
        raise NotImplementedError("result method must be implemented by subclasses.")

    def get_all_time_best(self) -> Tuple['Genome', float]:
        """
        Returns all-time best solution and its fitness
        """

    def write_to_file(self, gen_no: int):
        """
        Write solution in current generation to file
        """

    def setup_logger(self, log_path: str = None):
        """
        Sets up a logger for the solver.
        """

    def wrapup(self, n_best: int, precision: int):
        """
        Doing any necessary task after evolution has finished running.

        Note that this is different from `close()` which should handle any emergency 
        tasks like closing file IO.
        """

    def close(self):
        """
        Close any opened stream
        """

class Evaluator(Protocol):
    """
    Base class for evaluation functions.
    """
    measure_behaviour: bool

    def __init__(self):
        pass
        # self.fitnesses: List[float] = []

    def evaluate(self, solution: object, num_trials: int = None) -> Tuple[List, float, float, Sequence]:
        """
        Evaluates a given solution and returns its fitness.

        Returns a Tuple containing: fts_list, avg_fts, std_fts, behv
        - List of fitnesses for each trial
        - Average fitness
        - Standard Deviation of fitnesses
        - Behaviour measure (if measure_behaviour is enabled)
        """
        raise NotImplementedError("evaluate method must be implemented by subclasses.")

    def get_parameter_size(self) -> int:
        """
        Returns the size of the parameter space.
        """
        raise NotImplementedError("get_parameter_size method must be implemented by subclasses.")

    def setup_logger(self, log_file: str = None):
        """
        Sets up a logger for the evaluator.
        """
    
    def close(self):
        """
        Close any opened stream
        """

    # def generate_new_classes(self) -> None:
    #     """
    #     Update set of classes used for spike generation.
    #     Meant to be called at beginning of each generation.
    #     """
    #     pass

    # def setup_generation(self, gen_count: int, **kwargs):
    #     """
    #     Sets up at the beginning of each generation.  
    #     To be called outside the class (i.e. by `Manager`), before whole population is to be evaluated.
    #     """
    #     pass

    # def setup_individual(self, inv_count: int, **kwargs):
    #     """
    #     Sets up at the beginning of each individual evaluation.  
    #     To be called inside the class (within `evaluate()`), before trial evaluation loop is begun.
    #     """
    #     pass

    # def setup_trial(self, trial_count: int, **kwargs):
    #     """
    #     Sets up at the beginning of each trial evaluation.  
    #     To be called inside the class (within `evaluate()`), at the start of each iteration of the trial loop.
    #     """
    #     pass




class SpikeCoder(ABC):
    """
    An interface between RL Environment and SNN.
    """
    def encode(self, state: int | np.ndarray) -> np.ndarray:
        raise NotImplementedError()

    def decode(self, spikes: np.ndarray) -> int | None:
        raise NotImplementedError()

    def reset(self):
        raise NotImplementedError()

    @property
    def ready(self) -> bool:
        raise NotImplementedError()

    @property
    def input_size(self) -> int:
        raise NotImplementedError()

    @property
    def output_size(self) -> int:
        raise NotImplementedError()

    @property
    def window_size(self) -> int:
        raise NotImplementedError()


class Modulator(abc.ABC):
    @abc.abstractmethod
    def signal(self, locals: dict) -> float:
        pass

    def reset(self):
        pass

