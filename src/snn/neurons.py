import numpy as np
from typing import List, Literal
import warnings
from common.base import NeuronLayerProtocol


def leaky_integrate_and_fire(membrane, input_current, beta, threshold):
    spk = (membrane > threshold).astype(np.int8)

    membrane = beta * membrane + input_current - spk * threshold

    return membrane, spk

def trace_dx1(x, tau, spk, A=1.0):
    "Goes up by fixed magnitude A"
    dx = - x / tau + A * spk
    return dx

def trace_dx2(x, tau, spk, A):
    "Saturates between 0 and 1"
    dx = - x / tau + spk * A * (1 - x)
    return dx

def trace_dx3(x, tau, spk):
    "Goes up to a fixed value 1"
    dx = trace_dx2(x, tau, spk, A=1.0)
    return dx

def trace_x3(t, dt, tau, A):
    "Goes up to a fixed value 1"
    t = t * dt
    x = A * np.exp(-t / tau)
    return x

# Safer softmax with max normalisation to prevent exponential overflow with low temperature
def softmax(x, temperature=1.0):
    a = x / temperature
    a = a - np.max(a)
    ex = np.exp(a)
    return ex / np.sum(ex)

class NeuronLayer(NeuronLayerProtocol):
    """
    A class represnting a single vertical layer of spiking neurons.
    Must store:
    - membrane potential
    - whether neuron is spiking or not
    - time since last spike
    each of these as an array the size of N (N = number of neurons in the layer)

    The reason this is a layer instead of single neurons is so that operations can be performed on entire arrays,
    assuming a regular step-wise approach to simulating SNN.

    Can also get the trace which will convert the time since last spike to a value that decays since the last spike.
    Assumming each new spike resets the trace to its maximum value.
    """
    def __init__(self, size: int, *, tau_mem: float = None, tau_trace: float = None, dt: float = 1e-3, threshold: float = 1.0, 
                 wta: bool = False, membrane_noise: float = 0.0,
                 sim_method: Literal["event-driven", "step-wise"] = "step-wise",
                 tie_handling_wta: Literal["random", "all", "first"] = "random",
                 decayable: bool = None,
                 spike_method: Literal["deterministic", "stochastic"] = "deterministic", 
                 stochastic_type: Literal["softmax", "epsilon", "membrane_noise"] = "softmax",
                 softmax_temp: float = 1.0, minimum_exploration_rate: float = 1e-3,
                 epsilon: float = 0.1,
                 spike_condition: Literal["every", "input"] = None,
                 ignore_threshold_wta: bool = True,
                 reset_mechanism: Literal["rest", "zero", "subtract"] = "rest", mem_rest: float = 0.0, 
                 reset_condition: Literal["spike", "only-winner", "all-above", "all", "spike-and-above"] = "spike", delayed_wta: bool = False, 
                 trace_amp: float = 1.0, #trace_type: Literal["dx1", "dx2", "dx3", "dx4"] = None,
                 trace_type: Literal["cumulative", "recent", "dx1", "dx2", "dx3", "dx4", "none"] = "recent"):
        """
        Neurons within the same lateral layer

        Args:
            size (int): Number of neurons in this layer

            tau_mem (float, optional): Decay time constant for Membrane potential. Defaults to dt or `tau_trace` if specified.

            tau_trace (float, optional): Decay time constant for Neuronal Trace. Defaults to dt or `tau_mem` if specified.

            dt (float, optional): Size of simulation timestep. Defaults to 1e-3.

            threshold (float, optional): Spiking threshold. Defaults to 1.0.

            wta (bool, optional): Winner-Take-All. Defaults to False.

            membrane_noise (float): Standard Deviation of zero-centered Gaussian noise to be added to membrane potential. If zero, no noise is added. Defaults to 0.

            sim_method (Literal["event-driven", "step-wise"]): Method of simulation update (affects onlt Trace), 
                "event-driven" may be slower due to inefficient implementations. Defaults to "step-wise".

            tie_handling_wta (Literal["random", "all", "first"]): How to handle ties when winner-take-all and deterministic spiking. Defaults to "random".
                - If tie_handling_wta == "random": randomly choose between the winners
                - If tie_handling_wta == "all": all winners allowed to spike (may cause problems down the line if expecting only 1 spike)
                - If tie_handling_wta == "first": always choose the neuron with lower index (undesired behaviour)

            decayable (bool): Determines whether the neuron layer can be affected by exploration mechanics (e.g. `SNN.set_exploration_rate`). Specifically,
                if disabled, prevents the neuron `spike_method` and `softmax_temp` from being changed after init.
                By default, if this is left as `None`, will be set to True if `spike_method="stochastic"`

            spike_method (Literal["deterministic", "stochastic"]): Whether to spike deterministically or stochasticity based on membrane potential. 
                Only relevant if `wta=True`, Defaults to "deterministic".
                - If "deterministic": neuron with highest membrane potential will spike
                - If "stochastic": probability of spiking based on softmax of membrane potential (controlled by `softmax_temp`)

            stochastic_type (Literal["softmax", "epsilon"]): If `spike_method='stochastic'`, this will determine whether to use: 
                - softmax stochasticity: probability of spiking is based on membrane potential (controlled by `softmax_temp`)
                - epsilon-greedy stochasticity: where there is a fixed chance (controlled by `epsilon`) of spiking randomly, regardless of membrane potential.

            softmax_temp (float, optional): Temperature variable for softmax calculation. Applicable when `spike_method="softmax"` and `stochastic_type="softmax"`. 
            (Higher means more stochasticity, Lower means more deterministic).
                Only relevant if `spike_method="stochastic"`. Defaults to 1.0.

            minimum_exploration_rate (float, optional): _description_. Defaults to 1e-3.

            epsilon (float): Probability of spiking randomly, when `spike_method="softmax"` and `stochastic_type="epsilon"`. 
                Needs to be between 0 and 1. Defaults to `0.1`.

            spike_condition (Literal["every", "input"]): DEPRECATED. When is spiking being considered. If `input`, only when there is an input current; Otherwise "every". 
                Future versions will only use `spike_condition="every"` to avoid confusion. Defaults to "every".

            ignore_threshold_wta (bool, optional): Whether to consider threshold when setting spike when WTA.
                Only relevant if `wta=True`. Defaults to False.

            reset_mechanism (Literal["rest", "zero", "subtract"] = "rest"): When a neuron spikes, how should its membrane potential be reduced. Defaults to "rest".
                - If "rest": reset to `mem_rest`
                - If "zero": reset to 0.0 regardless of `mem_rest`
                - If "subtract": subtract current membrane potential by threshold value

            mem_rest (float, optional): Resting membrane potential. Affects membrane decay update (using this as a reference), and also reset value if `reset_mechanism="rest"`. 
                Defaults to 0.0.

            reset_condition (Literal["spike", "only-winner", "all-above", "all", "none"]): Which neuron should have its membrane reset after spiking. 
                Only relevant if `wta=True`. Defaults to "all-above".
                - If reset_condition == "only-winner", 
                    only the neuron that spiked (winner) gets their membrane reset.
                    Other non-spiking neurons with membranes above threshold, will automatically spike in the next step (hence, delayed)
                - If reset_condition == "all-above", 
                    all neurons with membranes above thresholds get reset, regardless of whether or not they spiked.
                - If reset_condition == "all",
                    all neurons get reset, regardless of their previous membrane potentials.
                - If reset_condition == "spike-and-above",
                    A union over the spiking neuron, and any neurons above threshold (May happen with stochastic spiking)

            delayed_wta (bool, optional): TO BE DEPRECATED. Doesn't do anything. Defaults to False.

            trace_amp (float, optional): Magnitude of the rise for neuronal trace update (only affects if `trace_type="cumulative"`). Defaults to 1.0.

            trace_type (Literal["cumulative", "recent", "dx1", "dx2", "dx3", "dx4", "none"]): How neuronal traces are being updated. 
                In future, only ("cumulative", "recent" and "none") will be supported. Defaults to "recent".

        """
        # Simulation parameters
        self.size = int(size)
        self.dt = dt
        self.sim_method = sim_method
        self._event_driven = sim_method == "event-driven"
        self._step_wise = sim_method == "step-wise"
        self._enable_trace = trace_type != "none"
        self._last_only = trace_type == "recent" 
        if trace_type.startswith("dx"): # Backwards compatibility
            self._last_only = True if trace_type in ["dx3", "dx4"] else False # dx2 and dx1 are cumulative traces

        # Deals with positive integer tau's as a unit of dt
        # if tau_mem is not None and isinstance(tau_mem, int):
        #     tau_mem = tau_mem * dt
        # if tau_trace is not None and isinstance(tau_trace, int):
        #     tau_trace = tau_trace * dt

        # Membrane potential parameters
        self.mem_rest = mem_rest
        self.tau_mem = tau_mem if tau_mem is not None else tau_trace if tau_trace is not None else dt
        self.beta_mem = np.exp(-self.dt / self.tau_mem) # Decay rate

        # Trace parameters
        self.tau_trace = tau_trace if tau_trace is not None else tau_mem if tau_mem is not None else dt
        self.trace_amp = trace_amp
        self.beta_trace = np.exp(-self.dt / self.tau_trace)  # Decay rate for trace

        # Spiking method: Stochasticity
        self._spike_method = spike_method
        self._stochastic_spike = spike_method == "stochastic"
        if stochastic_type is not None:
            assert stochastic_type in ("softmax", "epsilon", "membrane_noise"), "Unsupported stochastic type. " + f"Got {stochastic_type}"
        self._stochastic_type = stochastic_type if self._stochastic_spike else None
        self._decayable = bool(decayable) if self._stochastic_spike else None  # Determines if spike_method and softmax_temp can be set externally
        # Stochastic: softmax
        self._softmax_temp = softmax_temp if self._stochastic_spike and self._stochastic_type == "softmax" else None
        self._min_expl_rate = minimum_exploration_rate
        # Stochastic: epsilon
        self._epsilon = np.clip(epsilon, 0, 1) if self._stochastic_spike and self._stochastic_type == "epsilon" else None
        # Stochastic: membrane_noise
        self._add_mem_noise = (self._stochastic_type == "membrane_noise") or (membrane_noise > 0)
        self._mem_noise = max(0, float(membrane_noise)) if self._add_mem_noise else None
        
        
        # Winner-Take-All handling
        self.wta = wta if not self._stochastic_spike else True # Assume winner take all when spiking is stochastic
        self._tie_handling = tie_handling_wta
        # Spike condition: trigger for when to spike 
        if spike_condition is not None:
            warnings.warn("'spike_condition' has now been deprecated. Neurons will spike based on its membrane, i.e. `spike_condition=every`", category=FutureWarning)
        self.spike_condition = spike_condition if spike_condition is not None else "every"
        self._spike_cond_every = self.spike_condition == "every"
        self._spike_cond_input = self.spike_condition == "input"

        # if ignore_threshold_wta is not None:
        #     warnings.warn("'ignore_threshold' has been deprecated. Threshold will no longer be ignored, i.e. `_ignore_threshold = False`", category=FutureWarning)
        self._ignore_threshold_wta = False if ignore_threshold_wta is None else ignore_threshold_wta

        # Reset parameters
        self._init_threshold = threshold
        self.threshold = np.full((size,), threshold, dtype=np.float32)
        # Reset condition
        # if delayed_wta == True:
        #     reset_condition = "only-winner" # Backwards compatibility
        self.reset_condition = reset_condition
        self._reset_cond_spk = (reset_condition == "only-winner") or (reset_condition == "spike")
        self._reset_cond_abv = reset_condition == "all-above"
        self._reset_cond_all = reset_condition == "all"
        self._reset_cond_union = reset_condition == "spike-and-above"
        # Reset mechanism
        self.reset_mechanism = reset_mechanism
        if self.reset_mechanism == "zero":
            self.reset_mechanism = "rest"
            self.mem_rest = 0.0
        self._reset_mech_rest = self.reset_mechanism == "rest"
        self._reset_mech_subt = self.reset_mechanism == "subtract"

        # Membrane potential
        self.membrane = np.full((size,), mem_rest)
        # Spike status
        self.spike = np.zeros(size, dtype=np.int8)
        # Traces
        if self._enable_trace:
            if self._event_driven:
                # Time since last spike
                self.tssp = np.full(size, dtype=np.float32, fill_value=np.inf)
                self.last_peak = np.zeros(size, dtype=np.float32)
            elif self._step_wise:
                # Trace
                self._trace = np.zeros(size, dtype=np.float32)

    def reset(self):
        """
        Reset the neuron layer state.
        """
        self.threshold.fill(self._init_threshold)
        self.soft_reset()

    def soft_reset(self):
        self.membrane.fill(self.mem_rest)
        self.spike.fill(0)
        if self._enable_trace:
            if self._event_driven:
                self.tssp.fill(np.inf)
                self.last_peak.fill(0.0)
            elif self._step_wise:
                self._trace.fill(0.0)

    def forward(self, input_current: np.ndarray):
        """
        Update the neuron layer state based on the input current and time step.
        """
        # Reset the membrane potential from previous-step spiking
        self._reset_membrane()
        # Calculate the new membrane potential
        self._update_membrane(input_current)
        # Check which neuron to spike
        self._set_spike(input_current)
        # Update trace
        self._update_trace()
        # Membrane is left above threshold after spiking, because their values can both be recorded and plotted to match.

        return self.spike.astype(np.int8)

    def _reset_membrane(self):
        """
        Reset membrane potential based on `reset_condition` and whether winner-take-all is enabled.
        """
        cond = False
        # if self.wta:
        if self._reset_cond_spk:
        #   only the neuron that spiked (winner) gets their membrane reset.
        #   Other non-spiking neurons with membranes above threshold, will automatically spike in the next step (hence, delayed)
            cond = self.spike.astype(bool)
        elif self._reset_cond_abv:
        #   all neurons with membranes above thresholds get reset, regardless of whether or not they spiked.
            cond = (self.membrane >= self.threshold)
        elif self._reset_cond_union:
            # union over spiking neurons, and any neuron with membrane above threshold
            cond = np.logical_or(self.membrane >= self.threshold, self.spike)
        elif self._reset_cond_all:
        #   all neurons get reset, regardless of their previous membrane potentials.
            cond = True
        # else:
            # Reset normally if not Winner-Take-All
            # cond = self.spike.astype(bool)
        if self._reset_mech_rest:
            self.membrane[cond] = self.mem_rest
        elif self._reset_mech_subt:
            self.membrane[cond] -= self.threshold

    def _update_membrane(self, input_current: np.ndarray):
        """
        Calculate membrane decay in respect to resting potential and add input current.
        """
        self.membrane = self.beta_mem * (self.membrane - self.mem_rest) + input_current + self.mem_rest
        if self._add_mem_noise:
            noise = np.random.normal(0, self._mem_noise, size=self.size)
            self.membrane += (noise * input_current.astype(bool)) # Only apply noise to neuron with non-zero input current

    def _set_spike(self, input_current: np.ndarray):
        """
        Decide on which neuron to spike based on its current membrane potential and whether winner-take-all and stochasticity are enabled.
        """
        # Always reset previous timestep's spikes regardless of what happens next
        self.spike.fill(0)
        # # If there is no input, do not spike (only if spike_condition = "input") regardless of membrane potential
        # if self._spike_cond_input:
        #     if input_current is not None and sum(input_current) == 0:
        #         return
        #     else:
        #         above_thr = self.membrane >= self.threshold
        # # Otherwise, spike_condition = "every" and spiking will be considered every timestep
        # elif self._spike_cond_every:   
        #     above_thr = self.membrane >= self.threshold
        #     if sum(above_thr) == 0:
        #         return

        above_thr = self.membrane >= self.threshold
        # Deterministic spiking
        if not self._stochastic_spike:        
            # If Winner-Take-All, only one neuron can spike
            if self.wta:
                self._set_spike_wta(above_thr)
            else:
                # If not WTA, neuron with membrane above threshold will spike
                self.spike = (above_thr).astype(np.int8)
        # Stochastic spiking
        # Assumes WTA by default -> only one choice of neuron can spike stochastically
        else:
            # If no incoming current, do not spike!
            if len(input_current.nonzero()[0]) == 0:
                return
            # above_thr = self.membrane >= self.threshold
            if self._stochastic_type == "softmax":
                # if sum(above_thr) == 0:
                #     return
                # spike with probability based on membrane potentials (softmax with temperature)
                probs = softmax(self.membrane, temperature=self._softmax_temp)
                idx = np.random.choice(self.size, p=probs)
                self.spike[idx] = 1
            elif self._stochastic_type == "epsilon":
                # epsilon-greedy stochastic spiking
                if np.random.rand() < self._epsilon:
                    # If explore, spike randomly regardless of threshold
                    idx = np.random.randint(self.size)
                    self.spike[idx] = 1
                else:
                    # Otherwise, only spike when at least one above threshold
                    self._set_spike_wta(above_thr)
            elif self._stochastic_type == "membrane_noise":
                self._set_spike_wta(above_thr)

    def _set_spike_wta(self, above_thr):
        if not self._ignore_threshold_wta:
            if sum(above_thr) == 0:
                return
                # idx = np.argmax(self.membrane)
            if sum(above_thr) == 1:
                idx = np.where(above_thr)[0]
            elif sum(above_thr) > 0:
                if self.tie_handling_wta == "all":
                    idx = np.where(above_thr)[0]
                elif self.tie_handling_wta == "first":
                    idx = np.argmax(above_thr)
                elif self.tie_handling_wta == "random":
                    idx = np.random.choice(np.where(above_thr)[0])
        else:
            where_max = self.membrane == max(self.membrane)
            if sum(where_max) > 1:
                # If ties, 
                if self.tie_handling_wta == "all":
                    idx = np.where(where_max)[0]
                elif self.tie_handling_wta == "first":
                    idx = np.argmax(where_max)
                elif self.tie_handling_wta == "random":
                    idx = np.random.choice(np.where(where_max)[0])
            else:
                # Otherwise, spike based on highest membrane regardless of being below threshold or not
                idx = np.argmax(self.membrane)
        self.spike[idx] = 1
                
    def _update_trace(self):
        """
        Update the trace based on the time since last spike and the trace type.
        """
        if not self._enable_trace:
            return
        if self._event_driven:
            # Update the time since last spike
            self._update_tssp()
        elif self._step_wise:
            if self._last_only:
                # Most recent
                self._trace = np.where(self.spike, self.trace_amp, self._trace * self.beta_trace)
            else:
                # Cumulative
                decay = self._trace * self.beta_trace
                self._trace = np.where(self.spike, self.trace_amp + decay, decay)
            # if self.trace_type == "dx1":
            #     self._trace = self._trace + trace_dx1(self._trace, self.tau_trace/self.dt, self.spike, self.trace_amp)
            # elif self.trace_type == "dx2":
            #     self._trace = self._trace + trace_dx2(self._trace, self.tau_trace/self.dt, self.spike, self.trace_amp)
            # elif self.trace_type == "dx3":
            #     self._trace = trace_x3(self.tssp, self.dt, self.tau_trace, self.trace_amp)
            # elif self.trace_type == "dx4":
            #     self._trace = np.where(self.spike, self.trace_amp, self._trace * self.beta_trace)
        
    def _update_tssp(self):
        """
        Only for event-driven simulation. Updates time-since-last-spike, and last trace value.
        """
        # if self._event_driven:
        # Get indices of only neurons that spike, instead of performing calc on whole array
        spk_idx = self.spike.nonzero()[0]
        # For those that spikes, update peak _before_ updating tssp (since we want to get decayed value before rise)
        if self._last_only:
            # Most recent
            self.last_peak[spk_idx] = self.trace_amp
        else:
            # Cumulative trace
            self.last_peak[spk_idx] = trace_x3(self.tssp[spk_idx], self.dt, self.tau_trace, self.last_peak[spk_idx]) + self.trace_amp
        # Update time since last spike
        self.tssp += 1
        self.tssp[spk_idx] = 0

        # elif self._step_wise:
        #     if self.trace_type == "dx3":
        #         self.tssp = np.where(self.spike, 0, self.tssp + 1)

    # def get_trace(self):
    #     """
    #     Calculate the trace of the neuron layer based on the time since last spike.
    #     """
    #     t = self.dt * self.tssp
    #     return self.trace_amp * np.exp(-t / self.tau_trace)

    def get_trace(self, idx: List[int] | np.ndarray[int] = None) -> np.ndarray | None:
        if not self._enable_trace:
            return None
        if self._step_wise:
            return self._trace
        elif self._event_driven:
            if idx is None:
                return trace_x3(self.tssp, self.dt, self.tau_trace, self.last_peak)
            else:
                return trace_x3(self.tssp[idx], self.dt, self.tau_trace, self.last_peak[idx])

    def has_spike_trace(self) -> bool:
        return self._enable_trace

    def update_thresholds(self, delta_thr: np.ndarray):
        """
        Update the thresholds of the neuron layer by adding delta_thr.
        """
        self.threshold += delta_thr

    @property
    def membrane_noise(self) -> float:
        return self._mem_noise
    @membrane_noise.setter
    def membrane_noise(self, value: int | float):
        self._add_mem_noise = value > 0
        self._mem_noise = max(0, float(value))

    @property
    def trace(self) -> np.ndarray:
        """
        Returns the trace of the neuron layer.
        """
        return self.get_trace()

    @property
    def tau_trace(self):
        """
        Time constant for neuron trace
        
        If specified as integer or as value greater than 1, will be converted to units of `dt`.
        """
        return self._tau_trace
    @tau_trace.setter
    def tau_trace(self, value: int | float):
        if value <= 0:
            raise ValueError(f"tau_mem must not be negative or zero. Got {value}")
        if isinstance(value, int) or value >= 1:
            value = value * self.dt
        self._tau_trace = value

    @property
    def tau_mem(self):
        """
        Time constant for membrane potential. 
        
        If specified as integer or as value greater than 1, will be converted to units of `dt`.
        """
        return self._tau_mem
    @tau_mem.setter
    def tau_mem(self, value: int | float):
        if value <= 0:
            raise ValueError(f"tau_mem must not be negative or zero. Got {value}")
        if isinstance(value, int) or value >= 1:
            value = value * self.dt
        self._tau_mem = value

    @property
    def tie_handling_wta(self) -> Literal["random", "all", "first"]:
        return self._tie_handling

    @property
    def spike_method(self) -> str:
        return self._spike_method
    
    @spike_method.setter
    def spike_method(self, value: Literal["stochastic", "deterministic"]):
        # Do not set if this layer is not stochastic in the first place
        if not self._decayable:
            return
        assert value in ["stochastic", "deterministic"], "New spike method model not supported."
        self._spike_method = value
        self._stochastic_spike = self._spike_method == "stochastic"

    @property
    def exploration_rate(self) -> float:
        if self._stochastic_spike:
            if self._stochastic_type == "softmax":
                return self._softmax_temp
            elif self._stochastic_type == "epsilon":
                return self._epsilon
            elif self._stochastic_type == "membrane_noise":
                return self.membrane_noise
            else:
                return None
        else:
            return 0.0
    
    @exploration_rate.setter
    def exploration_rate(self, value: float):
        # Do not set if this layer is not stochastic in the first place
        if not self._decayable and not self._stochastic_spike:
            return
        assert isinstance(value, float | int) or len(value) == 1, "Only a scalar exploration rate can be passed to each neuron layer"
        # Also considers deterministic spiking if temperature is too low
        if np.abs(value) < self._min_expl_rate:
            value = 0.0
            self.spike_method = "deterministic"
        if self._stochastic_type == "softmax":
            self._softmax_temp = value
        elif self._stochastic_type == "epsilon":
            self._epsilon = np.clip(value, 0, 1)
        elif self._stochastic_type == "membrane_noise":
            self.membrane_noise = value

    def __repr__(self):
        return f"NeuronLayer(size={self.size}, tau_mem={self.tau_mem}, tau_trace={self.tau_trace}, threshold={self.threshold}, wta={self.wta})"
    def __str__(self):
        return self.__repr__()
    