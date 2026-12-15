import logging
import copy
import time
from pathlib import Path
from typing import Callable, Dict, Any, List, Sequence, Union, Tuple
import warnings
import multiprocessing as mp

import numpy as np
from numpy.typing import ArrayLike

from common.base import Genome, LearningRule, Evaluator
from common.utils import create_learning_rule, make_bc_func, create_collector, create_environment
from common import utils as cmutils
from snn import SNN, SNNSimulator
# from snn.spikegen import BinaryClassGenerator
import snn.spikegen as spkgen
from snn.spike_coding import SpikeCoderEnvWrapper
from rl.spike_coding import StateCoder
# from snn.spikegen import create_spikegen, create_poisson_class_timing, create_binary_class_timing
# import snn.spikegen
# from lrule import LearningRule
from lrule.arithmetic import MultiplyLearningRule
from rl import BaseMaze

from common.base import SpikeCoder


_valid_screening_test = ("check_minimum_active_inputs", "check_output_variability")


class RL_Evaluator(Evaluator):
    """
    Evaluator for most RL tasks

    Note on log_level:
    0 -- Nothing logged
    1 -- Only log aggregate information for each individual
    2 -- log trial information for each individual

    Args:
        Evaluator (_type_): _description_
    """
    def __init__(self, 
                 params: Dict, *,
                 env_params: Dict = None,
                 record_info: bool = False,
                 log_level: int = 2,
                 record_inter_fitness: bool = True,
                 precision: int = 3,
                 learning_rule: LearningRule = None,
                 max_steps: int = None,
                 max_episodes: int = None,
                 eval_episodes: int = None,
                 plastic_on_eval: bool = True,
                 replace_parameters: bool = False,
                 measure_behaviour: bool = False,
                 behaviour_params: dict = None,
                 create_dummy_rule: bool = True,
                 screening_tests: Dict[str, Any] = None,
                 **kwargs
                 ):
        super().__init__()
        # self.input_size = input_size
        params = copy.deepcopy(params)
        self.max_steps = max_steps
        self.max_episodes = max_episodes
        self.eval_episodes = eval_episodes
        self.plastic_on_eval = plastic_on_eval
        self.replace_parameters = replace_parameters
        # if self.num_simulation_steps is None:
        #     max_steps_per_eps = params.get("env_params", {}).get("max_steps", 0)
        #     if self.num_episodes is not None:
        #         self.num_simulation_steps = max_steps_per_eps * self.num_episodes
        #     else:
        #         raise ValueError("Either 'simulator_params.num_steps' or ('env_params.max_steps' and 'simulator_params.num_episodes') must be specified in params.")
        self.results_path: Path = None
        self._log_level = int(log_level)
        self.record_info = bool(record_info)
        self.record_inter_fitness = record_inter_fitness
        self.precision = precision if not record_inter_fitness else 1

        # Generation and other trackers
        # self.gen_count = 0
        # self.inv_count = 0
        # self.trial_count = 0

        # Initialise environment and spike coder
        if env_params is None:
            env_params = params.get("env_params", {})
        else:
            env_params = copy.deepcopy(env_params)
        # env_name = env_params.pop("name", None)
        # if env_name not in ENV_DICT:
        #     raise ValueError(f"Environment '{env_name}' not yet supported. "
        #                      f"Supported environments: {list(ENV_DICT.keys())}")
        # self.env: BaseMaze = ENV_DICT.get(env_name)(**env_params)
        self.env: BaseMaze = create_environment(**env_params)
        # num_states = self.env.observation_space.n
        # num_actions = self.env.action_space.n
        if "input_delay" in params["spike_coder_params"]:
            _new_spike_coding = False
        elif "window_size" in params["spike_coder_params"]:
            _new_spike_coding = True
        else:
            raise RuntimeError("Cannot determine whether to use the old or new spike coding regime." + \
                               "Available keys in spike_coder_params: " + str(params["spike_coder_params"].keys()))

        ## Spike encoder/decoder: interface between environment and SNN
        if _new_spike_coding:
            self.spike_coder: SpikeCoder = SpikeCoderEnvWrapper(self.env.observation_space, self.env.action_space, 
                                                            **params["spike_coder_params"])
        else:
            self.spike_coder = StateCoder(self.env.observation_space, self.env.action_space, 
                                      **params["spike_coder_params"])

        # Backward compatibility -> Construct a normal multiplicative external rule when `update_weights_on_etrace` is enabled
        snn_params: dict = params.get("snn_params")
        if snn_params.get("update_weights_on_etrace", None) is not None:
            etype = snn_params.pop("update_weights_on_etrace")
            ext_params = {f"use_eligibility_{etype}": True, "use_reward": True, "delta_weight": True, "trigger_condition": "on-step",
                          "gene_order": []}
            if "update_lrate" in snn_params:
                ext_params["learning_rate"] = snn_params.pop("update_lrate")
            ext_rule = MultiplyLearningRule(**ext_params)
        else:
            ext_rule = None

        ## Spiking Neural Netowrk
        self.snn = SNN(input_size=self.spike_coder.input_size, output_size=self.spike_coder.output_size, 
                       **params["snn_params"])
        # Reapply external rule
        if ext_rule is not None:
            self.snn.learning_rule = ext_rule

        ## Episode info collector for calculating fitness 
        self.fitness_collector = create_collector(env=self.env, **params["collector_params"])
        # Update min and max fitness from environment
        # self.reward_collector.min_fitness = self.env.get_min_reward()
        # self.reward_collector.max_fitness = self.env.get_max_reward()

        # Backward compatilibity -> CHeck if config has update condition from simulator_params
        simulator_params = params.get("simulator_params", {})
        _trigger_condition = None
        if "update_condition" in simulator_params:
            warnings.warn("This config uses 'update_condition' inside 'simulator_params'. Newer config should specify 'trigger_condition' within 'lrule_params'")
            _trigger_condition = simulator_params.pop("update_condition", None)

        ## Simulator: Putting everything together
        self.simulator = SNNSimulator(self.snn, self.env, self.spike_coder, self.fitness_collector,
                                      record_weights=record_info, 
                                      record_traces=record_info,
                                      record_pre_traces=record_info,
                                      record_post_traces=record_info,
                                      record_membrane=record_info,
                                      record_spikes=record_info,
                                      record_thresholds=record_info,
                                      record_eligibility_pre=record_info,
                                      record_eligibility_post=record_info,
                                      record_eligibility_stdp=record_info,
                                      record_eligibility_custom=record_info,
                                      **simulator_params
                                      )
        self.logger = None

        # Dummy Learning Rule for some pre-calculation
        if "arule_params" in params:
            self._lrule_params = params.get("arule_params", {})
            self._lrule_type = "ann"
        elif "lrule_params" in params:
            self._lrule_params = params.get("lrule_params", {})
            self._lrule_type = self._lrule_params.pop("type")
        else:
            raise RuntimeError("Cannot read learning rule params")
        # Move trigger condition from simulator_params
        if _trigger_condition is not None:
            if "trigger_condition" in self._lrule_params:
                warnings.warn("'trigger_condition' already specified in 'lrule_params'. Ignoring 'update_condition' in 'simulator_params'")
            else:
                self._lrule_params["trigger_condition"] = _trigger_condition
        self.dummy_rule = None
        if create_dummy_rule:
            self.dummy_rule = create_learning_rule(self._lrule_type, **self._lrule_params) 
        # For backward compatibility
        self._use_old_learning_rule = False
        if learning_rule is not None:
            warnings.warn("Passing 'learning_rule' to Evaluator init is being deprecated. Please pass learning_rule to `evaluator.evaluate(genome=learning_rule)` instead")
            self.dummy_rule = learning_rule
            self._use_old_learning_rule = True
            self.simulator.learning_rule = learning_rule

        # Novelty Search relevant parameters
        self.measure_behaviour = measure_behaviour
        self.behaviour_params = {} if behaviour_params is None or not self.measure_behaviour else behaviour_params
        if self.measure_behaviour:
            num_grid = self.behaviour_params.get("num_grid", 2)
            normalise = self.behaviour_params.get("normalise", False)
            self.bc_func = make_bc_func(self.dummy_rule.input_order, num_grid, normalise)
            self.bc_dim = num_grid ** len(self.dummy_rule.input_order)
        else:
            self.bc_func = None

        # Screening tests
        self._screening_tests: List[Callable] = []
        self._screening_test_names: List[str] = []
        if screening_tests is not None:
            for test, test_params in screening_tests.items(): 
                if test not in _valid_screening_test:
                    raise AssertionError(f"Unsupported screening test: {test}. Must be one of {_valid_screening_test}")
                func, test_name = cmutils.create_screening_test(test, **test_params)
                # test_func = lambda rule: func(rule, **test_params)
                self._screening_tests.append(func)
                self._screening_test_names.append(test_name)

           

    def get_parameter_size(self):
        """
        Returns the number of parameters in the genome required to build an Evolutionary Algorithm.
        """
        return self.dummy_rule.size if self.dummy_rule is not None else None
    
    def is_minimise(self):
        """
        Returns whether the optimisation is minimisation or maximisation.
        Depends on Fitnessor type.
        """
        return self.fitness_collector.minimise

    def get_target_fitness(self) -> float:
        """
        Returns the target fitness for the evaluation.
        This is used to determine when the optimisation should stop.
        """
        return self.fitness_collector.best_fitness

    def get_worst_fitness(self) -> float:
        return self.fitness_collector.worst_fitness

    def _setup_logger(self, logger: logging.Logger, logfile: str | Path = None):
        handler = logging.StreamHandler() if logfile is None else logging.FileHandler(logfile)
        formatter = logging.Formatter('%(asctime)s - %(message)s')
        handler.setFormatter(formatter)
        # Logging level
        logger.setLevel(logging.INFO)
        if not logger.hasHandlers():
            # Prevent adding multiple handlers if logger is already configured
            logger.addHandler(handler)

    def setup_logger(self, results_path: Path = None, multiprocessing_logger: bool = False,
                     logfile_name: str = None, fits_trial_file: str = None, 
                     fits_indiv_file: str = None, genome_file: str = None,
                     phenotype_file: str = None,
                     logger_name: str = "RL_Evaluator") -> str:
        self.results_path = results_path
        # self._log_info = max(0, self._log_info)
        # Set up logging to record runtime information
        # self._logfile_name = "log_trials.log"
        self._logfile_path = results_path / logfile_name if logfile_name is not None else None
        if logfile_name is not None and self.log_level > 0:
            if multiprocessing_logger:
                self.logger = mp.get_logger()
            else:
                self.logger = logging.getLogger(logger_name if logger_name is not None else __name__)
            self._setup_logger(self.logger, logfile=self._logfile_path)
            # handler = logging.StreamHandler() if results_path is None else logging.FileHandler(results_path / self._logfile_name)
            # formatter = logging.Formatter('%(asctime)s - %(message)s')
            # handler.setFormatter(formatter)
            # self.logger.setLevel(logging.INFO)
            # if self.logger.hasHandlers():
            #     # Prevent adding multiple handlers if logger is already configured
            #     self.logger.handlers.clear()
            # self.logger.addHandler(handler)

        # Setup three csv files: 
        # one for recording fitnesses in each trial
        # one for recording average fitness for each individual
        # one for recording genome of each individual
        if results_path is not None:
            # self._fits_trial_file = "fitness_per_trial.csv"
            self._fits_trial_file = fits_trial_file
            if self._fits_trial_file is not None:
                with open(self.results_path / self._fits_trial_file, "w") as f:
                    if self.record_inter_fitness:
                        f.write("gen,indiv,trial,fitness,intermediate\n")
                    else:
                        f.write("gen,indiv,trial,fitness\n")
            # self._fits_indiv_file = "fitness_per_indiv.csv"
            self._fits_indiv_file = fits_indiv_file
            if self._fits_indiv_file is not None:
                with open(self.results_path / self._fits_indiv_file, "w") as f:
                    f.write("gen,indiv,avg_fitness,std_fitness\n")
            # self._genome_file = "genome.csv"
            self._genome_file = genome_file
            if self._genome_file is not None:
                ndim = self.get_parameter_size()
                with open(self.results_path / self._genome_file, "w") as f:
                    f.write("gen,indiv," + ",".join(["gene_%02d" % i for i in range(ndim)]) + "\n")
            self._phenotype_file = phenotype_file
            if self._phenotype_file is not None:
                with open(self.results_path / self._phenotype_file, "w") as f:
                    f.write("gen,indiv,phenotype\n")

        return logger_name


    def evaluate(self, genome: np.ndarray | LearningRule | Genome = None, num_trials=1, 
                 gen_count: int = None, inv_count: int = None, 
                 trial_file: str | Path = None, genome_file: str | Path = None, phenotype_file: str | Path = None, indiv_file: str | Path = None,
                 logger_name: str = None, get_mp_logger: bool = False, log_file: str | Path = None,
                 ) -> Tuple[List, float, float, ArrayLike]:
        # Prepare output variables:
        fitnesses = []
        avg_fitness = None
        std_fitness = None
        behv = None

        # Retrieve logger if needed
        if logger_name is not None:
            self.logger = logging.getLogger(logger_name)
            self.logger.setLevel(logging.INFO)
        if get_mp_logger:
            self.logger = mp.get_logger()
        if self.logger is not None:
            self._setup_logger(self.logger, logfile=log_file)

        # Prefix for logging
        prefix = f"Gen {gen_count} | Ind {inv_count} - "

        # Record rule genotype and phenotype inof regardless of screening tests
        if self.logger is not None and self.log_level >= 1:
            self.logger.info(prefix + "Starting evaluation") 

        # Extract Genome vs Learning Rule
        if genome is not None:
            if isinstance(genome, LearningRule):
                rule = genome
            elif isinstance(genome, Genome):
                rule = create_learning_rule(self._lrule_type, parameters=genome.parameters, **self._lrule_params)
            elif isinstance(genome, np.ndarray) and self.dummy_rule is not None:
                if self._use_old_learning_rule:
                    rule = self.dummy_rule
                    rule.parameters = genome
                elif self.replace_parameters:
                    rule = self.dummy_rule
                    rule.parameters = genome
                else:
                    rule = create_learning_rule(self._lrule_type, parameters=genome, **self._lrule_params)
            else:
                raise ValueError("Parameters passed into evaluate must be either 'LearningRule', 'Genome' or an 'ArrayLike' object.")
        else:
            if self._use_old_learning_rule and self.dummy_rule is not None:
                rule = self.dummy_rule
            raise ValueError("A solution must be specified to be evaluated. Supported types: np.ndarray | LearningRule | Genome")
        genome: np.ndarray = rule.parameters

        # Perform screening test (if applicable)
        check_result = []
        for test, test_name in zip(self._screening_tests, self._screening_test_names):
            check, info = test(rule)
            check_result.append(check)
            if not check:
                if self.log_level >= 1:
                    self.logger.info(prefix + f"Failed test '{test_name}' with info {info}")

        # TODO: First apply genes to whole network, then synapses
        # Apply rule to simulator and network
        self.snn.learning_rule = rule

        self.write_genome(gen_count, inv_count, genome, file_name=genome_file)
        self.write_phenotype(gen_count, inv_count, rule, file_name=phenotype_file)

        # Measure behaviour characteristics of the learning rule (currently assumed to be separate from fitness evaluation)
        if self.measure_behaviour:
            behv = self.bc_func(rule=rule)

        # Early termination if the rule did not pass 1 of the screening tests
        if any((not check for check in check_result)):
            avg_fitness = self.fitness_collector.worst_fitness
            std_fitness = 0.0
            # Need to record the fitnesses to be used in plot_fitness_gen
            self.write_indiv(gen_count, inv_count, avg_fitness, std_fitness, file_name=indiv_file)
            return fitnesses, avg_fitness, std_fitness, behv

        # Start evaluation
        t00 = time.time()
        for i in range(num_trials):
            # if self._log_info >= 1:
            #     self.logger.info(f"Trial {i+1}/{num_trials}: Starting Evaluation...")
            # Set up the individual for evaluation
            # self.setup_trial(trial_count=i)
            
            # Reset everything
            self.simulator.reset()

            # Training
            t0 = time.time()
            self.simulator.run(num_steps=self.max_steps, num_eps=self.max_episodes)
            t1 = time.time()

            # Evaluation
            if self.eval_episodes > 0:
                self.simulator.soft_reset(deterministic=True)
                self.simulator.run(num_eps=self.eval_episodes, update=self.plastic_on_eval)

            # Final Fitness
            fitness = self.fitness_collector.get_fitness()
            fitnesses.append(fitness)

            if self.logger is not None  and self.log_level >= 2:
                self.logger.info(prefix + f"Trial {i+1}/{num_trials}: Fitness: {fitness} | Time taken: {t1 - t0:.4f} seconds.")
            # Get intermediate fitness across samples
            intermediate_fitness = self.simulator.get_intermediate_fitness() if self.record_inter_fitness else None
            self.write_trial(gen_count, inv_count, i, fitness, intermediate_fitness, precision=self.precision, file_name=trial_file)
        
        # if return_fitness_list:
        #     return fitnesses        
        
        avg_fitness = np.mean(fitnesses, where=~np.isnan(fitnesses))
        std_fitness = np.std(fitnesses, where=~np.isnan(fitnesses))
        

        t10 = time.time()
        if self.logger is not None  and self.log_level >= 1:
            self.logger.info(prefix + f"Finished Evaluation | Avg Fitness: {avg_fitness} (STD: {std_fitness}) |  Time taken: {t10 - t00:.4f} seconds")
        self.write_indiv(gen_count, inv_count, avg_fitness, std_fitness, file_name=indiv_file)

        # if return_std:
        #     return avg_fitness, std_fitness
        # else:
        #     return avg_fitness

        return fitnesses, avg_fitness, std_fitness, behv

    # def setup_generation(self, gen_count: int, num_sets: int = None, record_classes: bool = None, **kwargs):
    #     self.gen_count = gen_count
        # if self.pattern_type == "poisson_a":
        #     params = self.pattern_params.copy()
        #     if num_sets is not None:
        #         params["num_sets"] = num_sets
        #     self.classes = spkgen.create_poisson_class_timing(
        #         **params
        #     )
        #     record_classes = record_classes if record_classes is not None else self._record_classes
        #     if record_classes:
        #         self.write_classes(self.results_path, gen_count)

    # def setup_individual(self, inv_count: int, **kwargs):
    #     self.inv_count = inv_count
        
    # def setup_trial(self, trial_count: int, **kwargs):
    #     self.trial_count = trial_count
        # # If Poisson Type A, update classes with the current set of classes.
        # if self.pattern_type == "poisson_a":
        #     self.spikegen.update_classes(self.classes[trial_count % len(self.classes)])
        # # If Poisson Type B, generate new set of classes for each trial.
        # elif self.pattern_type == "poisson_b":
        #     params = self.pattern_params.copy()
        #     patterns, labels = spkgen.create_poisson_patterns_and_labels(
        #         **params
        #     )
        #     self.classes = patterns
        #     self.spikegen.update_classes(self.classes, labels=labels)

    def write_classes(self, gen):
        pass
        # with open(self.results_path / "classes.txt", "a") as f:
        #     f.write(f"Generation: {gen}\n")
        #     for i, pairs in enumerate(self.classes):
        #         for j, cls in enumerate(pairs):
        #             f.write(f"Pair: {i:>2}, Class: {j:>2}, {cls.tolist()}\n")

    def write_trial(self, gen: int, indiv: int, trial: int, fitness: float, inter_fitness: List[float] = None, precision: int = 1,
                    file_name: str | Path = None):
        """
        Records generation number, individual number, trial number, final fitness, and intermediate fitness at the end of each trial.
        """
        if file_name is None:
            if self.results_path is not None and self._fits_trial_file is not None:
                file_name = self.results_path / self._fits_trial_file
            else:
                return
        with open(file_name, "a") as f:
            if inter_fitness is not None:
                inter_fitness_str = ','.join([f"{fit:.{precision}f}" for fit in inter_fitness])
                f.write(f"{gen},{indiv},{trial},{fitness:.{precision}f},{inter_fitness_str}\n")
            else:
                f.write(f"{gen},{indiv},{trial},{fitness:.{precision}f}\n")

    def write_indiv(self, gen: int, indiv: int, avg_fitness: float, std_fitness: float, precision: int = 3,
                    file_name: str | Path = None):
        """
        Records generation number, individual number, average fitness, and standard deviation of fitness for each individual.
        """
        if file_name is None:
            if self.results_path is not None and self._fits_indiv_file is not None:
                file_name = self.results_path / self._fits_indiv_file
            else:
                return
        with open(file_name, "a") as f:
            f.write(f"{gen},{indiv},{avg_fitness:.{precision}f},{std_fitness:.{precision}f}\n")

    def write_genome(self, gen: int, indiv: int, genome: np.ndarray, precision: int = 6,
                    file_name: str | Path = None):
        """
        Records generation number, individual number, and genome for each individual.
        """
        if file_name is None:
            if self.results_path is not None and self._genome_file is not None:
                file_name = self.results_path / self._genome_file
            else:
                return
        with open(file_name, "a") as f:
            genome_str = ','.join([f"{param:.{precision}f}" for param in genome])
            f.write(f"{gen},{indiv},{genome_str}\n")

    def write_phenotype(self, gen: int, indiv: int, rule: LearningRule | Genome,
                    file_name: str | Path = None):
        """
        Records generation number, individual number, and phenotype for each rule.
        """        
        if file_name is None:
            if self.results_path is not None and self._phenotype_file is not None:
                file_name = self.results_path / self._phenotype_file
            else:
                return
        with open(file_name, "a") as f:
            pheno = str(rule).replace("\n", " ")
            f.write(f"{gen},{indiv},\"{pheno}\"\n")


    def close(self):
        pass

    @property
    def log_level(self) -> int:
        """
        How detailed to record things:  
        Level 0: No files recorded
        Level 1: Genome and Individual average fitness recorded
        Level 2: Trial intermediate fitness recorded
        """
        return self._log_level