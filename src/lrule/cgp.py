"""
Cartesian Genetic Programming: graph program, and learning rule
"""
import copy, re
from typing import Any, Dict, List, Sequence, Tuple, Literal, Callable
from enum import IntEnum

import numpy as np
from numpy.typing import ArrayLike

from lrule.base import BaseLearningRule
from common.base import Genome, Parameter
from genome.genome import EvolvableLearningRule, SimpleGenome


def safe_divide(x, y):
    return np.where(y==0, 0.0, x/y)
    # if y == 0:
    #     return 0.0
    # else:
    #     return x / y

def make_const_func(c):
    c = float(c)
    def func(x, y):
        return np.full_like(x, fill_value=c, dtype=float)
    return func


def extract_const_from_str(s):
    m= re.match(r"^const\(([^()]+)\)", s)
    return float(m.group(1))


FUNCTION_LIST = [
    np.add,
    np.subtract,
    np.multiply,
    np.divide
]

FUNC_DICT = {
    "add": np.add,
    "subtract": np.subtract,
    "multiply": np.multiply,
    "divide": safe_divide,
    # "const": make_const_func,
}

FUNC_SYMBOLS = {
    "add": "+",
    "subtract": "-",
    "multiply": "*",
    "divide": "/"
}


class CGP_Graph(Genome):
    GENE_TYPE = IntEnum('GeneType', ["Connection", "Function", "Output"])

    def __init__(self, 
                 n_inputs: int, n_outputs: int, n_rows: int, n_cols: int, *,
                 genome: list = None, parameters: np.ndarray = None,
                 function_list: List[Callable] = None, arity: int = 2, levels_back: int = None, allow_input_anywhere: bool = False,
                 add_constant_inputs: List[float] = None,
                 input_names: List[str] = None, output_names: List[str] = None,
                #  mutation_rate: int | float = 0.1, mu_c: float = None, mu_f: float = None, mu_o: float = None,
                #  mutation_method: Literal["point", "prob"] = "point",
                 seed: int = None):
        self._constant_inputs = []
        if add_constant_inputs is not None:
            assert isinstance(add_constant_inputs, Sequence | np.ndarray), f"Got type={type(add_constant_inputs)}"
            assert all([isinstance(c, float | int) for c in add_constant_inputs]), f"Got value={add_constant_inputs}"
            self._constant_inputs = [float(c) for c in add_constant_inputs]
            # n_inputs += len(self._constant_inputs)
        self._ni = n_inputs + len(self._constant_inputs)
        self._ni_real = n_inputs # Number of non-constants inputs
        self._no = n_outputs
        self._nr = n_rows
        self._nc = n_cols
        self._nn = self._nr * self._nc
        self._a = arity
        self._l = levels_back if levels_back is not None else self._nc
        self._allow_inputs = allow_input_anywhere

        # Allele length
        self._al = self._a + 1
        # Genome length
        self._lg = self._nn * self._al + self._no
        # Maximum nodes (inputs + internal)
        self._m = self._ni + self._nn
        # Maxmimum nodes (inputs + internal + outputs)
        self._mo = self._ni + self._nn + self._no

        # functions
        self.function_list = []
        self._func_list_names = []
        if function_list is None:
            # self.function_list = FUNCTION_LIST
            # self._func_list_names = []
            for f_name, func in FUNC_DICT.items():
                self.function_list.append(func)
                self._func_list_names.append(f_name)
        else:
            # Check if passed in function is a callable
            for f in function_list:
                if isinstance(f, Callable):
                    self.function_list.append(f)
                    self._func_list_names.append(f.__name__)
                elif isinstance(f, str):
                    # Try getting function from available function
                    f = str(f).lower()
                    try:
                        if f.startswith("const"):
                            # Extract out constant part of the expression
                            c = extract_const_from_str(f)
                            func = make_const_func(c=c)
                        else:
                            func = FUNC_DICT.get(f)
                    except:
                        raise Exception(f"Could not find/construct function \'{f}\' from function list")
                    self.function_list.append(func)
                    self._func_list_names.append(f)

        # self.function_list = FUNCTION_LIST if function_list is None else function_list
        self._nf = len(self.function_list)

        # Mutation
        # self.mutation_method = mutation_method
        # if mutation_method == "point":
        #     if isinstance(mutation_rate, float) and (0 <= mutation_rate < 1.0):
        #         self._mu_min = int(mutation_rate * self._lg)
        #         self._mu_rate = mutation_rate
        #     elif isinstance(mutation_rate, int) and (1 <= mutation_rate <= self._lg):
        #         self._mu_min = int(mutation_rate)
        #         self._mu_rate = mutation_rate / self._lg
        #     else:
        #         raise ValueError(f"Invalid mutation rate. Must be either fraction [0, 1) or an integer between [0, {self._lg}]")
        # # TODO: Add probabilistic mutation
        # elif mutation_method == "prob":
        #     raise NotImplementedError("Probabilistic mutation not yet implemented")
        # Internal arrays
        self._genome_internal = np.zeros((self._nr, self._nc, self._al), dtype=np.int16)
        self._genome_output = np.zeros((self._no), dtype=np.int16)

        # Init genome
        if parameters is not None and genome is None:
            genome = np.asarray(parameters, dtype=int)
        if genome is not None:
            self._fill_genome(genome)
            self._check_valid_genome()
        else:
            self._create_random_genome(seed=seed)

        # Find active nodes
        self._active_nodes: List[int] = []
        self._find_active_nodes()

        # Activation arrays
        # Starts with empty dimension in axis=1 to allow broadcasting to fit input size if needed
        self._node_outputs = np.zeros((self._mo, 1), dtype=np.float64)

        # Input/Output names used for expressions
        self.input_names: List[str] = None
        self.output_names: List[str] = None
        if input_names is None:
            if self._ni_real <= 10:
                self.input_names = ["x_%01d" % i for i in range(self._ni_real)]
            elif self._ni_real <= 100:
                self.input_names = ["x_%02d" % i for i in range(self._ni_real)]
            else:
                self.input_names = ["x_%d" % i for i in range(self._ni_real)]
        else:
            assert len(input_names) == self._ni_real
            self.input_names = [str(name) for name in input_names]
        # Add optional Constants to input names
        if len(self._constant_inputs) > 0:
            self.input_names += [str(c) for c in self._constant_inputs]
        # Process Output names
        if output_names is None:
            if self.n_outputs <= 10:
                self.output_names = ["y_%01d" % i for i in range(self.n_outputs)]
            elif self.n_outputs <= 100:
                self.output_names = ["y_%02d" % i for i in range(self.n_outputs)]
            else:
                self.output_names = ["y_%d" % i for i in range(self.n_outputs)]
        else:
            assert len(output_names) == self.n_outputs
            self.output_names = [str(name) for name in output_names]

        # Make and store expression
        self._expr = self._create_expression()

    def reset(self, ns_in: int = None):
        self._node_outputs.fill(np.nan)
        # Perform output array reshaping to match input sample size
        if ns_in is not None: 
            ns_curr = self._node_outputs.shape[1]
            in_size = self._node_outputs.shape[0]
            # Check if current sample size is compatible with new sample size
            if ns_in == ns_curr:
                # If both equal, nothing needed
                pass
            elif ns_in == 1:
                # If new size is one, just slice current one
                self._node_outputs = self._node_outputs[:, :1].copy()
            # elif ns_in > ns_curr and ns_curr == 1:
            #     self._node_outputs = np.broadcast_to(self._node_outputs, (in_size, ns_in)).copy()
            #     # self._node_outputs.setflags(write=True)
            else:
                # Broadcasting only works if either one dimension is 1 or they are equal (doesn't work by divisibility)
                # Hence, every other condition requires stripping previous array to (x, 1) before broadcasting
                self._node_outputs = np.broadcast_to(self._node_outputs[:, :1], (in_size, ns_in)).copy()
                # a copy is returned to allow flags (OWNDATA, WRITEABLE) to be True
            # else:
            #     raise ValueError(f"Broadcasting not possible between input array: (ni, {ns_in}) and current output array: {self._node_outputs.shape}")


    def forward(self, inp: ArrayLike, squeeze: bool = False):
        # inp = np.squeeze(inp) # Remove empty dimension
        ns = 1 if inp.ndim == 1 else inp.shape[0] # assume sample is in first dimension 
        inp = inp.T # Reshape for putting into output storage
        self.reset(ns_in=ns)
        self._node_outputs[:self._ni_real, :] = inp
        if len(self._constant_inputs) > 0:
            # Fill constants
            for i, c in enumerate(self._constant_inputs):
                self._node_outputs[self._ni_real+i, :] = c

        for node in self._active_nodes:
            # Internal nodes
            # Get genome
            i, j = self.flat_to_coord(node - self._ni)
            gene = self._genome_internal[i, j, :]
            func = self.function_list[gene[-1]]
            inp_ix = gene[:self._a].flat
            inp = np.take(self._node_outputs, inp_ix, axis=0)
            result = func(*inp)
            self._node_outputs[node, :] = result
        for i, out_node in enumerate(self._genome_output):
            # Output nodes
            result = np.take(self._node_outputs, out_node, axis=0)
            self._node_outputs[i + self._m, :] = result

        if not squeeze:
            return self._node_outputs[self._m:, :]
        else:
            return np.squeeze(self._node_outputs[self._m:, :])

    def get_bounds(self) -> Tuple[List, List]:
        """
        Return [lower, upper) boundaries for each gene in the genome.  
        Lower bounds are inclusive, while upper bounds are exclusive.  
        All values between bounds are assumed to be integers.

        Returns:
            Tuple[List, List]: Tuple of (lower, upper) boundary lists
        """
        lower, upper = [], []

        for gene in range(self._lg):
            gene_type = self._determine_gene_type(gene)
            if gene_type == self.GENE_TYPE.Output:
                low = 0
                high = self.n_input_internal_nodes
            elif gene_type == self.GENE_TYPE.Function:
                low = 0
                high = self.n_func
            elif gene_type == self.GENE_TYPE.Connection:
                i, j, k = self.flat_to_coord_3d(gene)
                high, low = self._get_column_bounds(j)
            lower.append(low)
            upper.append(high)
        return lower, upper

    def get_gene_dtypes(self):
        return [int for _ in range(self.size)]

    def mutate(self, rate: float, scale: float = None, method: str = "resample", **kwargs) -> "CGP_Graph":
        """
        Mutate current graph and produce a new copy of an offspring.
        """
        if method != "resample":
            raise ValueError("Methods other than 'resample' not supported with CGP_Graph")
        offspring = copy.deepcopy(self)
        offspring._mutate(rate)
        offspring._find_active_nodes()
        offspring.recalculate_expression()
        return offspring

    def crossover(self, other: 'CGP_Graph', rate: int):
        raise TypeError("Crossover is not supported with Cartesian Genetic Programming graph objects.")

    def _mutate(self, rate: float) -> np.ndarray[int]:
        # TODO: Add probabilistic mutation
        # For now, assume point mutation
        
        # Find gene id to mutate based on _mu_min
        rate = np.clip(rate, 0, 1, dtype=np.float32)
        # min_gene_to_mutate = rate * self.size
        gene_to_mutate = np.random.randint(self.size, size=(int(rate * self.size), ))

        for gene in gene_to_mutate:
            gene_type = self._determine_gene_type(gene)
            # Output genes
            if gene_type == self.GENE_TYPE.Output:
                idx = gene - (self._nn * self._al)
                self._genome_output[idx] = np.random.randint(self.n_input_internal_nodes)
            # Function genes
            elif gene_type == self.GENE_TYPE.Function:
                idx = self.flat_to_coord_3d(gene)
                self._genome_internal[idx] = np.random.randint(self._nf)
            # Connection gene
            elif gene_type == self.GENE_TYPE.Connection:
                i, j, k = self.flat_to_coord_3d(gene)
                valid_genes = self._find_permissable_connection_genes(j)
                self._genome_internal[i, j, k] = np.random.choice(valid_genes)
            else:
                raise ValueError(f"Gene ID {gene} with Type: {gene_type} not valid.")
            
        return gene_to_mutate

    def _create_random_genome(self, seed: int = None):
        if seed is not None:
            np.random.seed(seed)
        # Randomise connection genes
        for j in range(self._nc):
            req_shape = self._genome_internal[:, j, :self._a].shape
            if self._allow_inputs:
                permissables = self._find_permissable_connection_genes(j)
                self._genome_internal[:, j, :self._a] = np.random.choice(permissables, size=req_shape)
            else:
                upper_bound, lower_bound = self._get_column_bounds(j)
                self._genome_internal[:, j, :self._a] = np.random.randint(lower_bound, upper_bound, size=req_shape)
        # Randomise function genes
        req_shape = self._genome_internal[:, :, self._a].shape
        self._genome_internal[:, :, self._a] = np.random.randint(0, self._nf, size=req_shape)
        # Randomise output genes
        self._genome_output[:] = np.random.randint(0, self._m, size=self._genome_output.shape)
        

    def _get_column_bounds(self, j) -> tuple:
        """Return (upper, lower) bounds of a connection gene positioned in column j"""
        upper_bound = self._ni + j*self._nr
        lower_bound = 0 if j < self._l else self._ni + (j - self._l)*self._nr
        return upper_bound, lower_bound
    
    def _find_permissable_connection_genes(self, j) -> np.ndarray:
        """
        Returns permissable input nodes into connection genes given a column id, *j*.  
        If `allow_inputs_anywhere = True`, also includes input node id's.
        """
        upper_bound, lower_bound = self._get_column_bounds(j)
        permissables = np.arange(lower_bound, upper_bound)
        if self._allow_inputs and j >= self._l:
            # Appends input nodes to permissable genes
            permissables = np.concatenate([np.arange(self._ni), permissables])
        return permissables
        
    def _determine_gene_type(self, gene: int) -> int:
        """
        Determine whether gene is a connection (0), function (1) or output (2) gene.
        """
        assert 0 <= gene <= self._lg, f"Gene id: {gene} is outside of valid range [0, {self._lg}]"
        # Output gene
        if gene >= (self._nn * self._al):
            return self.GENE_TYPE.Output
        elif gene % self._al == self._a:
            return self.GENE_TYPE.Function
        else:
            return self.GENE_TYPE.Connection

    def _fill_genome(self, genome: list):
        """
        When a genome is given, fill it into `_genome_internal` and `_genome_output` properly
        """
        # Check if genome is in tuple form or flat
        if len(genome) == (self._nn + self._no):
            # allele genome
            for o in range(self._no):
                self._genome_output[o] = genome[self._nn+o][0]
            for i in range(self._nn):
                allele = genome[i]
                self._genome_internal[i % self._nr, i // self._nr, :] = allele
        elif len(genome) == (self._lg):
            # flat genome
            self._genome_output[:] = genome[-self._no:]
            for i in range(self._nn):
                allele = genome[(self._al * i):(self._al * (i+1))]
                self._genome_internal[i % self._nr, i // self._nr, :] = allele
        else:
            raise ValueError("Length of genome does not match either (n_n + n_o) or (n_n*(a + 1) + n_o)")
        
    def _check_valid_genome(self):
        # TODO: More detailed error message by checking 2 clauses separately and using np.where
        # Check function
        fi = self._genome_internal[:, :, -1]
        assert np.all(0 <= fi) & np.all(fi < self._nf), "Function gene outside scope"
        # if not (0 <= self._genome_internal < self._nf):
            # idx = np.where(0 <= self._genome_internal < self._nf)
            # raise ValueError(f"Genome not outside function length {self._nf} at nodes: {idx}")
        # Check output
        assert np.all(0 <= self._genome_output) & np.all(self._genome_output < (self._ni + self._nn)), "Output genes invalid"
        # if not (self._nn <= self._genome_output < (self._nn + self._no)):
            # idx = np.where(self._nn <= self._genome_output < (self._nn + self._no)) + self._nn
            # raise ValueError(f"Invalid output gene at: {idx}")
        # Check connection genes
        for g in range(self._a):
            # c = self._genome_internal[:, :, g]
            for j in range(self._nc):
                # TODO: Support for "allow_input_anywhere"
                upper_bound, lower_bound = self._get_column_bounds(j)
                for i in range(self._nr):
                    v = self._genome_internal[i, j, g]
                    if lower_bound <= v < upper_bound:
                        # Check if valid for column
                        continue
                    elif self._allow_inputs and (0 <= v < self._ni):
                        # Check if in input
                        continue
                    else:
                        p = self.coord_to_flat_3d(i, j, g)
                        raise AssertionError(f"Invalid connection gene at position {p} (Row: {i}, Column: {j}, Gene: {g}). " +
                                             f"Valid range is [{lower_bound}, {upper_bound})" +
                                             (f" or [0, {self._ni}). " if self._allow_inputs else ". ") +
                                             f"Got value: {v}")
                # if not self._allow_inputs:
                #     assert np.all(lower_bound <= c[:, j]) & np.all(c[:, j] < upper_bound), f"Connection gene invalid at column {j}"
                # else:


    def _find_active_nodes(self):
        self._active_nodes = []
        nodes_to_test = [] # Create a separate array to test to avoid including input nodes in final array
        nodes_to_test.extend(self._genome_output)
        for oi in nodes_to_test:
            if (oi - self._ni) < 0:
                # Ignore if input node
                continue
            else:
                if oi not in self._active_nodes: # Avoid double counting
                    self._active_nodes.append(oi)
                i, j = self.flat_to_coord(oi - self._ni)
                gene = self._genome_internal[i, j, :]
                # Check each connection genes in this node
                for conn_gene in gene[:-1]:
                    if (conn_gene - self._ni) < 0:
                        # Ignore if input node
                        continue
                    if conn_gene not in nodes_to_test:
                        self._active_nodes.append(conn_gene)
                        nodes_to_test.append(conn_gene)
        self._active_nodes = np.sort(np.array(self._active_nodes))
        
    ## HELPER FUNCTIONs

    def flat_to_coord(self, idx: int) -> tuple:
        if idx < 0:
            raise Warning(f"Flat index {idx} should be non-negative integer")
        i = idx % self._nr
        j = idx // self._nr
        return i, j
    
    def flat_to_coord_3d(self, idx: int) -> tuple:
        """
        Convert single genome index to 3-dim indices
        """
        if idx < 0:
            raise Warning(f"Flat index {idx} should be non-negative integer")
        k = idx % self._al
        id2d = idx // self._al
        i = id2d % self._nr
        j = id2d // self._nr
        return i, j, k

    def coord_to_flat(self, i: int, j: int) -> int:
        return j * self._nr + i

    def coord_to_flat_3d(self, i: int, j: int, k: int) -> int:
        n = self.coord_to_flat(i, j)
        return n * self._al + k

    def get_active_inputs(self) -> List[int]:
        """Return list of inputs which are contained in final expression in either of the output nodes"""
        input_nodes = []
        for node in self._genome_output:
            if (node < self.n_inputs) and (node not in input_nodes):
                input_nodes.append(node)
        for internal_node in self.active_nodes:
            i,j,f = self[internal_node]
            for node in (i,j):
                if (node < self.n_inputs) and (node not in input_nodes):
                    input_nodes.append(node) 
        return input_nodes

    def get_active_variable_inputs(self) -> List[int]:
        """Similar to `get_active_inputs()` but only return inputs which are not constants."""
        return [node for node in self.get_active_inputs() if node < self.n_variable_inputs]

    def __equal__(self, other: 'CGP_Graph') -> bool:
        pass

    @property
    def n_inputs(self):
        """Number of input nodes (including constants)"""
        return self._ni
    @property
    def n_variable_inputs(self):
        """Number of variable inputs (excluding constants), i.e. inputs that come externally to the `forward()`"""
        return self._ni_real
    @property
    def n_nodes(self):
        """Number of internal nodes"""
        return self._nn
    @property
    def n_outputs(self):
        """Number of output nodes"""
        return self._no
    @property
    def n_input_internal_nodes(self):
        """Number of inputs and internal nodes"""
        return self._m
    @property
    def n_total_nodes(self):
        """Number of all nodes (input + internal + output)"""
        return self._mo
    @property
    def n_rows(self):
        """Number of rows in internal nodes"""
        return self._nr
    @property
    def n_cols(self):
        """Number of columns in internal nodes"""
        return self._nc
    @property
    def n_func(self):
        """Number of available functions"""
        return self._nf
    @property
    def arity(self):
        """Maximum inputs into function"""
        return self._a
    @property
    def allele_length(self):
        """Length of allele, or tuple representation in each node"""
        return self._al
    @property
    def levels_back(self):
        """How many columns are inputs to internal nodes allowed to connect back."""
        return self._l
    
    @property
    def size(self):
        "Complete genome size : (n_outputs + n_nodes * (arity + 1))"
        return self._lg

    @property
    def genome(self):
        return np.r_[self._genome_internal.swapaxes(0, 1).flatten(order="C"), self._genome_output]

    @genome.setter
    def genome(self, value):
        self._genome_internal.fill(0)
        self._genome_output.fill(0)
        self._fill_genome(value)
        self._check_valid_genome()
        # Update pre-calculated fields
        self._find_active_nodes()
        self.recalculate_expression()

    @property
    def parameters(self):
        """Alias for genome"""
        return self.genome

    @parameters.setter
    def parameters(self, value: Sequence | np.ndarray):
        assert len(value) == self.size, "Length of new genome must be equal to current genome size " + self.size + f". Got size={len(value)}"
        self.genome = value
    
    @property
    def active_nodes(self):
        return self._active_nodes

    def _get_expr(self, idx):
        if 0 <= idx < self.n_inputs:
            return self.input_names[idx]
        elif self.n_inputs <= idx < self.n_input_internal_nodes:
            i, j = self.flat_to_coord(idx - self.n_inputs)
            c1, c2, f = self._genome_internal[i, j, :]
            func_name = self._func_list_names[f]
            if func_name.startswith("const"):
                c = extract_const_from_str(func_name)
                return f"{c}"
            else:
                func = FUNC_SYMBOLS.get(func_name)
                x1 = self._get_expr(c1)
                x2 = self._get_expr(c2)
                return f"({x1} {func} {x2})"
        else:
            raise ValueError(f"Invalid node index: {idx}")

    def _create_expression(self) -> str:
        s = ""
        for o, outp in enumerate(self._genome_output):
            expr = self._get_expr(outp)
            outp_name = self.output_names[o]
            s += f"{outp_name} = {expr}\n"
        return s.strip()

    def recalculate_expression(self):
        self._expr = self._create_expression()

    def _tuplify_genome(self) -> str:
        internals = self._genome_internal.swapaxes(0, 1).reshape(-1, self._al).tolist()
        outputs = self._genome_output.tolist()
        return str(internals + outputs)

    def __getitem__(self, index):
        if not index >= self._ni:
            raise IndexError(f"Index values must be >= number of inputs {self._ni}. Got {index}")
        if not index < self._mo:
            raise IndexError(f"Index value must be < total number of nodes {self._mo}. Got {index}")
        if index < self._m:
            i, j = self.flat_to_coord(index - self._ni)
            return self._genome_internal[i, j, :]
        elif index >= self._m:
            return self._genome_output[index - self._m]
        else:
            raise IndexError(f"Invalid index {index}")

    def display_active_nodes(self):
        """Print out which nodes are active, and their connection and output genes."""
        s = "CGP Graph (active nodes only)" + "\n"
        s += "Input Nodes: " + str([*range(self._ni)]) + "\n"
        for node in self.active_nodes:
            s += f"Node {node}: " + str(self[node]) + "\n"
        for oi, o in enumerate(self._genome_output):
            s+= f"Output {oi}: Node " + str(o) + "\n"
        s = s.rstrip("\n")
        print(s)

    @property
    def expression(self) -> str:
        return self._expr

    def __str__(self):
        return self.expression

    def __repr__(self):
        return f"CGP_Graph({self._tuplify_genome()}, \nn_inputs={self.n_inputs}, n_rows={self.n_rows}, n_cols={self.n_cols}, n_outputs={self.n_outputs}, " + \
            f"\nfunction_list={self._func_list_names})"


class CGP_Rule(BaseLearningRule, EvolvableLearningRule):
    """
    Learning Rule version of CGP.
    Contains a CGP graph calibrated to synaptic update
    """
    graph: CGP_Graph
    default_gene_order = ("graph")

    def __init__(self, *, 
                 parameters: ArrayLike = None, genes: List[Parameter] = None, 
                 genes_to_encode: List[Dict] | Dict[str, Dict] = None, gene_order: Sequence[str] = None, 
                 n_rows: int = 1, n_cols: int = 1, 
                 function_list: List[Callable] = None,
                 arity: int = 2, levels_back: int = None, allow_input_anywhere: bool = False,
                 mutation_rate: int | float = 0.1, mu_c: float = None, mu_f: float = None, mu_o: float = None,
                 mutation_method: Literal["point", "prob"] = "point",
                 seed: int = None,
                 learning_rate: float = 1.0, learning_rate_thr: float = 0.1, threshold_agg_func: Literal["max", "min", "mean", "sum"] = "mean",
                trigger_condition: Literal["on-timestep", "on-step", "on-reward", "on-end"] = None,
                delta_weight: bool = False, delta_threshold: bool = False, delta_eligibility: bool = False,
                use_trace_pre: bool = False, use_trace_post: bool = False, use_spike_pre: bool = False, use_spike_post: bool = False,
                use_weights: bool = False, use_reward: bool = False, 
                use_eligibility: bool = False, use_eligibility_pre: bool = False, use_eligibility_post: bool = False, 
                use_eligibility_stdp: bool = False, use_eligibility_custom: bool = False,
                 **kwargs):
        BaseLearningRule.__init__(self,
            learning_rate=learning_rate, 
            learning_rate_thr=learning_rate_thr,threshold_agg_func=threshold_agg_func, 
            trigger_condition=trigger_condition, 
            delta_weight=delta_weight, delta_threshold=delta_threshold, delta_eligibility=delta_eligibility,
            use_trace_pre=use_trace_pre, use_trace_post=use_trace_post, use_spike_pre=use_spike_pre, use_spike_post=use_spike_post,
            use_weights=use_weights, use_reward=use_reward,
            use_eligibility=use_eligibility, use_eligibility_pre=use_eligibility_pre, use_eligibility_post=use_eligibility_post,
            use_eligibility_stdp=use_eligibility_stdp, use_eligibility_custom=use_eligibility_custom,
        )

        self.graph = CGP_Graph(
            n_inputs=self.input_size, n_outputs=self.output_size, n_rows=n_rows, n_cols=n_cols,
            # genome=parameters,
            function_list=function_list, arity=arity, 
            levels_back=levels_back, allow_input_anywhere=allow_input_anywhere,
            # mutation_method=mutation_method, mutation_rate=mutation_rate, mu_c=mu_c, mu_f=mu_f, mu_o=mu_o,
            seed=seed,
            input_names=self.input_order, output_names=[f"delta_{x}" for x in self.output_order],
            **kwargs
        )

        # self.genome = SimpleGenome(parameters=self.parameters)

        EvolvableLearningRule.__init__(self, parameters=parameters, genes=genes, genes_to_encode=genes_to_encode, gene_order=gene_order)

    def _build_gene_specs(self) -> Dict[str, Dict[str, Any]]:
        specs = super()._build_gene_specs()
        low, high = self.graph.get_bounds()
        specs.update({
            "graph": dict(kind="discrete", length=self.graph.size, low=np.array(low), high=np.array(high)),
        })
        return specs

    def _apply_gene_values(self):
        super()._apply_gene_values()
        if self.contains_gene("graph"):
            graph_genome = self.values.get("graph")
            self.graph.genome = graph_genome

    def forward(self, inp):
        outp = self.graph.forward(inp)
        return outp.reshape(-1, self.output_size)

    def mutate(self, rate: float, scale: float, method: str,) -> 'CGP_Rule':
        new_graph = self.graph.mutate(mutation_rate=rate, scale=scale, method=method)
        new_rule = copy.copy(self)
        new_rule.graph = new_graph
        return new_rule

    def crossover(self, other: 'CGP_Rule', rate: float) -> 'CGP_Rule':
        new_genome = self.genome.crossover(other.genome, rate)
        return self.__class__(parameters=new_genome.parameters, **self.to_dict())
        # return super().crossover(other, rate)

    def to_dict(self):
        d = super().to_dict()
        d.update(
            dict(
                n_rows = self.graph.n_rows, 
                n_cols = self.graph.n_cols, 
                function_list = self.graph.function_list,
                arity = self.graph.arity, 
                levels_back = self.graph.levels_back, 
                allow_input_anywhere = self.graph._allow_inputs,
                # mutation_rate = self.graph._mu_rate, 
                # mutation_method = self.graph.mutation_method,
            )
        )
        return d

    def get_active_inputs(self) -> List[int]:
        return self.graph.get_active_inputs()

    def get_active_variable_inputs(self) -> List[int]:
        return self.graph.get_active_variable_inputs()

    # @property
    # def size(self):
    #     return self.graph.size
    
    # @property
    # def parameters(self):
    #     return self.graph.genome
    
    # @parameters.setter
    # def parameters(self, value):
    #     self.graph.genome = value

    # Alias
    # genome = parameters

    @property
    def expression(self) -> str:
        return self.graph.expression

    def __repr__(self):
        return f"CGP_Rule(\ngraph={repr(self.graph)}, \ninput_order={self.input_order}, outputs={self.output_order}, \nlearning_rate={self.learning_rate:.3g}, trigger_condition={self.trigger_condition}\n)"

    def __str__(self):
        return "{" + ", ".join([f"{k}: {v}" if k != "graph" else f"{k}: \'{str(self.graph)}\'" for k,v in self.values.items()]) + "}"
    
