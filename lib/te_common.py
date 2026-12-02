# © 2020-2026 Flora Canou
# This work is licensed under the GNU General Public License version 3.
# Version 2.0.0

import fractions, functools, itertools, warnings
import numpy as np
from scipy import linalg
from sympy.matrices import Matrix, normalforms
from sympy import gcd
np.set_printoptions (suppress = True, linewidth = 256, precision = 3)

def primes_gen ():
    """
    Prime number generator. Infinite sieve of Erathosthenes from
    https://eli.thegreenplace.net/2023/my-favorite-prime-number-generator/. 
    """
    composites = {}
    q = 2
    while True:
        if q not in composites:
            composites[q**2] = [q]
            yield q
        else:
            for p in composites[q]:
                composites.setdefault(p + q, []).append(p)
            del composites[q]
        q += 1

# stock prime list, up to the 24th (89)
# create on start
PRIME_LIST_LEN = 24
PRIME_LIST = list (itertools.islice (primes_gen (), PRIME_LIST_LEN))

def prime_list (length): 
    """Returns the list of prime numbers of a specified length. """
    if length <= len (PRIME_LIST): 
        return PRIME_LIST[:length]
    else: 
        return list (itertools.islice (primes_gen (), length))

class AXIS:
    ROW, COL, VEC = 0, 1, 2

class SCALAR:
    OCTAVE = 1
    CENT = 1200

def as_list (main): 
    """Converts the input to a list. Existing lists are not copied. """
    if isinstance (main, list):
        return main
    else:
        try:
            return list (main)
        except TypeError:
            return [main]

def pad_vectors (vector_list, length = None): 
    """
    Pads a list of vectors with zeros. 
    Used for forming matrices from a list of varied-length vectors. 
    """
    length = length or max (vector_list, key = len).__len__ () # finds the max length
    return [np.pad (vector, (0, length - len (vector))) for vector in vector_list]

def row_stack_pad (vector_list, length = None): 
    """Row-stack with zero-padding. """
    return np.vstack (pad_vectors (vector_list, length))

def column_stack_pad (vector_list, length = None):
    """Column-stack with zero-padding. """
    return np.column_stack (pad_vectors (vector_list, length))

class Ratio (fractions.Fraction):
    """Ratio in fraction. Inherits native Python Fraction class. """

    def __init__ (self, numerator = 0, denominator = None):
        
        # check for overflow
        if (self._numerator >= np.iinfo (int).max or self._numerator <= np.iinfo (int).min 
                or self._denominator >= np.iinfo (int).max or self._denominator <= np.iinfo (int).min): 
            raise OverflowError ("value not safe to convert.")

        # check for regularity
        if self._numerator == 0: 
            raise ValueError ("irregular number not supported yet. ")
    
    @property
    def num (self): 
        return self._numerator

    @property
    def den (self): 
        return self._denominator
    
    @classmethod
    def from_string (cls, s):
        """
        Creates a ratio from a string.
        Deprecated since v2.0.0 as string can be entered directly now. 
        """
        warnings.warn ("Ratio.from_string is deprecated. " \
            "Enter the string directly instead. ", FutureWarning)
        return cls (s)

    @classmethod
    def from_tuple (cls, t):
        """Creates a ratio from a list/tuple."""
        match len (t):
            case 0:
                return cls (1, 1)
            case 1:
                return cls (t[0], 1)
            case 2: 
                return cls (t[0], t[1])
            case _:
                raise IndexError ("too many values provided.")

    def value (self):
        """
        Returns the value of the ratio as a float. 
        Deprecated since v2.0.0 as conversion is now trivial. 
        """
        warnings.warn ("Ratio.value is deprecated. " \
            "Use np.float64 (r) for Ratio r instead. ", FutureWarning)
        return np.float64 (self)

    def oct_count (self): 
        """Returns the number of full octaves the ratio has."""
        # NOTE: "oct" is a reserved word
        return np.floor (np.log2 (np.float64 (self))).astype (int)

    def eq_count (self, eq): 
        """
        Enter a ratio for the equave, 
        returns the number of full equaves the ratio has.
        """
        if eq == 2: 
            return self.oct_count ()
        else:
            return self.__eq_count (eq)
            
    def __eq_count (self, eq):
        return (np.log2 (np.float64 (self))//np.log2 (np.float64 (eq))).astype (int)

    def oct_reduce (self): 
        """Returns the octave-reduced ratio."""
        # NOTE: "oct" is a reserved word
        oct_count = self.oct_count ()
        if oct_count >= 0:
            return Ratio (self.num, self.den*2**oct_count)
        else:
            return Ratio (self.num*2**(-oct_count), self.den)

    def eq_reduce (self, eq):
        """Enter a ratio for the equave, returns the equave-reduced ratio."""
        eq = as_ratio (eq)
        if eq == 2:
            return self.oct_reduce ()
        else:
            return self.__eq_reduce (eq)

    def __eq_reduce (self, eq):
        eq_count = self.__eq_count (eq)
        if eq_count >= 0:
            return Ratio (self.num*eq.den**eq_count, self.den*eq.num**eq_count)
        else:
            return Ratio (self.num*eq.num**(-eq_count), self.den*eq.den**(-eq_count))

    def oct_complement (self):
        """Returns the octave-complement ratio."""
        # NOTE: "oct" is a reserved word
        return Ratio (self.den*2, self.num)

    def eq_complement (self, eq):
        """Enter a ratio for the equave, returns the equave-complement ratio."""
        eq = as_ratio (eq)
        if eq == 2.:
            return self.oct_complement ()
        else:
            return self.__eq_complement (eq)

    def __eq_complement (self, eq):    
        return Ratio (self.den*eq.num, self.num*eq.den)

def as_ratio (n):
    """Returns a Ratio object. Existing Ratio objects are not copied. """
    return n if isinstance (n, Ratio) else Ratio (n)

class Subgroup:
    """Subgroup profile of ji."""

    def __init__ (self, monzos, *, normalize = True, saturate = False):
        # construct the basis matrix
        monzos = np.asarray (monzos)
        self._basis_matrix = canonicalize (
            monzos, saturate, axis = AXIS.COL) if normalize else monzos

        # normalize to positive pitches
        for i, si in enumerate (self._basis_matrix.T):
            ratio = monzo2ratio (si)
            if ratio.num < ratio.den: 
                self._basis_matrix[:, i] *= -1

    @property
    def basis_matrix (self): 
        return self._basis_matrix

    @classmethod
    def from_ratios (cls, ratios, normalize = True, saturate = False):
        """Constructs a subgroup from a list of ratios. """
        monzos = column_stack_pad ([ratio2monzo (as_ratio (entry)) for entry in ratios])
        return cls (monzos, normalize = normalize, saturate = saturate)

    def to_ratios (self, evaluate = False):
        """Returns a list of ratios in Ratio objects or floats."""
        ratio_list = []
        for entry in self.basis_matrix.T: 
            ratio = monzo2ratio (entry)
            if evaluate: 
                ratio = np.float64 (ratio)
            ratio_list.append (ratio)
        return ratio_list

    def ratios (self, evaluate = False): 
        """Alias of to_ratios. Deprecated since v1.19.0. """
        warnings.warn ("`Subgroup.ratios` is deprecated. " \
            "Use `Subgroup.to_ratios` instead. ", FutureWarning)
        return to_ratios (evaluate = evaluate)

    def cokernel_basis (self): 
        """Returns a basis matrix for the cokernel. Alias: Subgroup.cokernel. """
        # there's no inverse for this since it won't preserve the torsion
        # and not even the dimension if the subgroup is full-rank
        return canonicalize (
            antinullspace (self.basis_matrix), axis = AXIS.ROW)

    cokernel = cokernel_basis

    def just_tuning_map (self, scalar = SCALAR.OCTAVE): #in octaves by default
        """Returns the just tuning map for the basis. """
        primes = prime_list (self.basis_matrix.shape[0])
        return scalar*(np.log2 (primes) @ self.basis_matrix)

    def is_power (self):
        """
        Returns whether the subgroup is represented by a basis 
        of only primes and/or their powers. Such a basis allows no distinction 
        between inharmonic and subgroup tunings for tenney-weighted norms. 
        """
        return (all (np.count_nonzero (row) <= 1 for row in self.basis_matrix)
            and all (np.count_nonzero (row) <= 1 for row in self.basis_matrix.T))

    def is_prime_power (self): 
        """Alias of Subgroup.is_power. Deprecated since v2.0.0. """
        warnings.warn ("`Subgroup.is_prime_power` is deprecated. " \
            "Use `Subgroup.is_power` instead. ", FutureWarning)
        return self.is_power ()

    def is_prime (self):
        """
        Returns whether the subgroup is represented by a basis 
        of only primes. Such a basis allows no distinction 
        between inharmonic and subgroup tunings for all norms. 
        """
        return (self.is_power ()
            and np.all (self.basis_matrix[self.basis_matrix != 0] == 1))

    def minimal_prime_subgroup (self):
        """Returns the smallest prime subgroup that contains this subgroup. """
        selector = self.basis_matrix.nonzero ()[0] #row indices of nonzero entries
        monzos = np.zeros ((self.basis_matrix.shape[0], len (selector)), dtype = int)
        monzos[selector, np.arange (len (selector))] = 1
        return Subgroup (monzos)

    def reconstruct (self, subgroup_monzos): 
        """
        Reconstructs a subgroup monzo matrix in terms of JI. 
        Vector/matrix in vector/matrix out. Inverse of Subgroup.represent. 
        """

        # trim/pad zeros
        length1, length2 = subgroup_monzos.shape[0], self.basis_matrix.shape[1]
        if length1 > length2: 
            split = np.split (subgroup_monzos, [length2])
            if np.all (split[1]) == 0: 
                subgroup_monzos = split[0]
            else: 
                raise ValueError ("improper subgroup monzo matrix. ")
        elif length1 < length2: 
            if subgroup_monzos.ndim == 1: 
                subgroup_monzos = np.pad (subgroup_monzos, (0, length2 - length1))
            else: 
                subgroup_monzos = column_stack_pad (subgroup_monzos.T, length = length2)
        
        return self.basis_matrix @ subgroup_monzos

    def represent (self, monzos): 
        """
        Represents a monzo matrix in terms of the subgroup. 
        Vector/matrix in vector/matrix out. Inverse of Subgroup.reconstruct. 
        """

        # trim/pad zeros
        length1, length2 = monzos.shape[0], self.basis_matrix.shape[0]
        if length1 > length2: 
            split = np.split (monzos, [length2])
            if np.all (split[1]) == 0: 
                monzos = split[0]
            else: 
                raise ValueError ("improper monzo matrix. ")
        elif length1 < length2: 
            if monzos.ndim == 1: 
                monzos = np.pad (monzos, (0, length2 - length1))
            else: 
                monzos = column_stack_pad (monzos.T, length = length2)

        # find the subgroup monzos
        subgroup_monzos = linalg.pinv (self.basis_matrix) @ monzos

        # test for improper monzo matrix
        # NOTE: linalg.pinv can introduce small numerical errors
        if not np.allclose (self.basis_matrix @ subgroup_monzos, monzos, rtol = 0, atol = 1e-6): 
            raise ValueError ("improper monzo matrix. ")
        
        # convert to integer type if possible
        subgroup_monzos_rd = np.rint (subgroup_monzos)
        if np.allclose (subgroup_monzos, subgroup_monzos_rd, rtol = 0, atol = 1e-6):
            subgroup_monzos = subgroup_monzos_rd.astype (int)
        else:
            warnings.warn ("non-integer result. Possibly improper monzo matrix. ")

        return subgroup_monzos

    def restrict (self, breeds): 
        """
        Restricts a breed matrix to the subgroup. 
        Vector/matrix in vector/matrix out. 
        """

        # trim/pad zeros
        length1, length2 = breeds.shape[-1], self.basis_matrix.shape[0]
        if length1 > length2: 
            split = np.split (breeds, [length2])
            if np.all (split[1]) == 0: 
                breeds = split[0]
            else: 
                raise ValueError ("improper monzo matrix. ")
        elif length1 < length2: 
            if breeds.ndim == 1: 
                breeds = np.pad (breeds, (0, length2 - length1))
            else: 
                breeds = row_stack_pad (breeds, length = length2)

        return breeds @ self.basis_matrix

    def basis_matrix_to (self, other = None):
        """
        Returns the basis matrix with respect to another subgroup.
        Displaced by relative_basis_matrix since v2.0.0. 
        """
        warnings.warn ("`Subgroup.basis_matrix_to` is deprecated. " \
            "Use `relative_group` instead. ", FutureWarning)
        return relative_basis_matrix (self, other)
    
    def index (self, other = None):
        """
        Returns what fraction the subgroup is to another subgroup. 
        Displaced by relative_index since v2.0.0. 
        """
        warnings.warn ("`Subgroup.index` is deprecated. " \
            "Use `relative_index` instead. ", FutureWarning)
        return relative_index (self, other)

    def __str__ (self):
        """Returns its dot notation."""
        return ".".join (entry.__str__ () for entry in self.to_ratios ())

    def __len__ (self):
        """Returns its own rank."""
        return self.basis_matrix.shape[1]

    def __eq__ (self, other):
        return (isinstance (other, Subgroup) 
            and np.array_equal (self.basis_matrix, other.basis_matrix))

def relative_basis_matrix (subgroup1, subgroup2 = None):
    """
    Returns the basis matrix of the first subgroup with respect to 
    the other subgroup. Defaults to the minimal prime subgroup if not specified. 
    Otherwise equivalent to subgroup2.represent (subgroup1.basis_matrix). 
    """
    if subgroup2 is None: 
        subgroup2 = subgroup1.minimal_prime_subgroup ()
    
    return subgroup2.represent (subgroup1.basis_matrix)

def relative_index (subgroup1, subgroup2 = None):
    """
    Returns what fraction the first subgroup is to the other subgroup. 
    Defaults to the minimal prime subgroup if not specified. 
    1: it's a formally prime subgroup; inf: it's a degenerate subgroup. 
    Used to validate temperament complexity and badness. 
    """
    if subgroup2 is None: 
        subgroup2 = subgroup1.minimal_prime_subgroup ()
    
    try:
        return linalg.det (subgroup2.represent (subgroup1.basis_matrix))
    except ValueError:
        return np.inf

class Norm: 
    """Tenney-Wilson parametric norm profile for the tuning space."""

    def __init__ (self, wtype = None, wmode = 1, wstrength = 1, skew = 0, order = 2):
        if wtype: 
            wmode, wstrength = self.__presets (wtype)
        
        self.wmode = wmode
        self.wstrength = wstrength
        self.skew = skew
        self.order = order

    @staticmethod
    def __presets (wtype):
        match wtype.lower (): 
            case "tenney":
                wmode, wstrength = 1, 1
            case "wilson" | "benedetti":
                wmode, wstrength = 0, 1
            case "equilateral":
                wmode, wstrength = 0, 0
            case _:
                warnings.warn ("weighter type not supported, using default (\"tenney\")")
                wmode, wstrength = 1, 1
        return wmode, wstrength

    def __weight_vec (self, primes):
        """Returns the interval weight vector for a list of formal primes. """

        if not isinstance (self.wmode, (int, np.integer)):
            raise TypeError ("non-integer modes not supported. ")
        wmode = self.wmode if self.wstrength else 0
        wstrength = self.wstrength

        def modal_weighter (primes, m): 
            if m == 0: 
                return primes
            elif m > 0: 
                return modal_weighter (2*np.log2 (primes), m - 1)
            else: 
                return modal_weighter (np.exp2 (primes/2), m + 1)

        return (modal_weighter (np.asarray (primes), wmode)/2)**wstrength

    def __interval_weight (self, primes):
        """Returns the interval weight matrix for a list of formal primes. """
        return np.diag (self.__weight_vec (primes))

    def __val_weight (self, primes):
        """Returns the val weight matrix for a list of formal primes. """
        return np.diag (1/self.__weight_vec (primes))

    def __interval_skew (self, primes):
        """Returns the interval skew matrix for a list of formal primes. """
        if self.skew == 0:
            return np.eye (len (primes))
        elif self.order == 2:
            return np.append (np.eye (len (primes)), self.skew*np.ones ((1, len (primes))), axis = 0)
        else:
            raise NotImplementedError ("Skew only works with Euclidean norm as of now.")

    def __val_skew (self, primes):
        """Returns the val skew matrix for a list of formal primes. """
        if self.skew == 0:
            return np.eye (len (primes))
        elif self.order == 2:
            # equivalent to linalg.pinv (self.interval_skew (primes))
            # but for skew = np.inf and for better performance
            r = 1/(len (primes)*self.skew + 1/self.skew)
            kr = 1/(len (primes) + 1/self.skew**2)
            return np.append (
                np.eye (len (primes)) - kr*np.ones ((len (primes), len (primes))),
                r*np.ones ((len (primes), 1)), axis = 1)
        else:
            raise NotImplementedError ("Skew only works with Euclidean norm as of now.")

    def val_transform (self, subgroup_vals, subgroup = None): 
        """Returns the transformed subgroup-val matrix. """
        primes = (subgroup.to_ratios (evaluate = True) 
            if subgroup is not None else prime_list (subgroup_vals.shape[-1]))
        return subgroup_vals @ self.__val_weight (primes) @ self.__val_skew (primes)

    def interval_transform (self, subgroup_intervals, subgroup = None): 
        """Returns the transformed subgroup-interval matrix. """
        primes = (subgroup.to_ratios (evaluate = True) 
            if subgroup is not None else prime_list (subgroup_intervals.shape[0]))
        return self.__interval_skew (primes) @ self.__interval_weight (primes) @ subgroup_intervals

# canonicalization functions

def __hnf (main):
    """Normalizes a matrix row-style to the Hermite normal form. """
    return np.flip (np.array (
        normalforms.hermite_normal_form (Matrix (np.flip (main).T)).T, dtype = int))

def __sat (main):
    """
    Saturates a matrix row-style, Pernet-Stein method.
    Requires full-rank, so best to use with __hnf. 
    """

    def __hnf_col (main): 
        # equivalent to __hnf (main.T).T
        return np.flip (np.array (
            normalforms.hermite_normal_form (Matrix (np.flip (main))), dtype = int))

    r = Matrix (main).rank ()
    return np.rint (linalg.inv (__hnf_col (main)[:, :r]) @ main).astype (int)

def canonicalize (main, saturate = True, axis = AXIS.ROW, *, normalize = None):
    """
    Normalizes a matrix to Hermite normal form, 
    and optionally saturates it along a certain axis. 
    """

    if normalize is not None: 
        warnings.warn ("The parameter \"normalize\" is deprecated and has no effects. ", \
        FutureWarning)

    if axis == AXIS.ROW:
        if saturate: 
            return __hnf (__sat (__hnf (main)))
        else: 
            return __hnf (main)
    elif axis == AXIS.COL:
        if saturate: 
            return np.flip (__hnf (__sat (__hnf (np.flip (main).T)))).T
        else: 
            return np.flip (__hnf (np.flip (main).T)).T

canonicalise = canonicalize

# initialization functions

def __get_length (main, axis):
    """Gets the length along a certain axis."""
    match axis:
        case AXIS.ROW:
            return main.shape[1]
        case AXIS.COL:
            return main.shape[0]
        case AXIS.VEC:
            return main.size

def setup (main, subgroup, axis):
    """
    Returns the default subgroup for a main array if the subgroup is not provided. 
    Otherwise, tries to match the dimensionalities for a main matrix and a subgroup
    along a certain axis. 
    """
    main = np.asarray (main)
    length_main = __get_length (main, axis)
    if subgroup is None: 
        subgroup = Subgroup (np.eye (length_main, dtype = int))
    else: 
        length_subgroup = len (subgroup)
        if length_main != length_subgroup:
            warnings.warn ("dimensionalities do not match. " \
                "Casting to the smaller dimensionality. ")
            dim = min (length_main, length_subgroup)
            match axis:
                case AXIS.ROW:
                    main = main[:, :dim]
                case AXIS.COL:
                    main = main[:dim, :]
                case AXIS.VEC:
                    main = main[:dim]
            subgroup.basis_matrix = subgroup.basis_matrix[:, :dim]
    return main, subgroup

# conversion functions

def monzo2ratio (monzo, *, subgroup = None):
    """Takes a monzo, returns the ratio object. """

    if subgroup is not None: 
        warning.warn ("The `subgroup` parameter is deprecated. " \
            "Apply subgroup.reconstruct to the monzo first. ", 
            FutureWarning)
        monzo = subgroup.reconstruct (monzo)
    
    return __monzo2ratio (monzo)

def __monzo2ratio (monzo):
    primes = prime_list (len (monzo))
    num, den = 1, 1
    for i, mi in enumerate (monzo):
        if mi > 0:
            num *= primes[i]**mi
        elif mi < 0:
            den *= primes[i]**(-mi)
    return Ratio (num, den)

def ratio2monzo (ratio, *, subgroup = None):
    """Takes a ratio object, returns the monzo. """
    if ratio < 0:
        raise ValueError ("invalid ratio. ")

    if subgroup is not None: 
        warning.warn ("The `subgroup` parameter is deprecated. " \
            "Apply Subgroup.represent to the result. ", 
            FutureWarning)
        return subgroup.represent (__ratio2monzo (ratio))
    
    return __ratio2monzo (ratio)

def __ratio2monzo (ratio, *, primes = PRIME_LIST):
    # optimized for stock primes
    # this is faster than using the generator from the start
    # only switch to the generator on failure
    num, den = ratio.num, ratio.den
    monzo = []
    for entry in primes:
        order = 0
        while num % entry == 0:
            order += 1
            num //= entry
        while den % entry == 0:
            order -= 1
            den //= entry
        monzo.append (order)
        if num == 1 and den == 1:
            break
    else: #retry using the generator
        monzo = __ratio2monzo (ratio, primes = primes_gen ())
    return np.array (monzo)

def __reduce_fraction (matrix):
    """Reduces a fractional SymPy matrix object to integer. """
    return matrix/functools.reduce (gcd, tuple (matrix))

def __matrix2array (matrix): 
    """Converts a SymPy matrix object to integer NumPy array. """
    return np.array (matrix, dtype = int).squeeze ()

def nullspace (covectors):
    """
    Returns the row-style nullspace matrix. 
    Does not guarantee saturation, so apply canonicalize after this. 
    """
    # SymPy's Matrix.nullspace returns a list of fractional matrix objects
    # the bulk of this deals with the conversion to the integer form in 2d array
    nullspace = [__matrix2array (__reduce_fraction (entry)) 
        for entry in Matrix (covectors).nullspace ()]
    return (np.column_stack (nullspace) 
        if nullspace else np.array ([], dtype = int))

def antinullspace (vectors):
    """
    Returns the column-style nullspace matrix. 
    Equivalent to antitranspose-sandwiched nullspace, 
    where *antitranspose* refers to flip and transpose. 
    Does not guarantee saturation, so apply canonicalize after this. 
    """
    # SymPy's Matrix.nullspace returns a list of fractional matrix objects
    # the bulk of this deals with the conversion to the integer form in 2d array
    antinullspace = [__matrix2array (__reduce_fraction (entry)) 
        for entry in Matrix (np.flip (vectors.T)).nullspace ()]
    return (np.flip (np.vstack (antinullspace)) 
        if antinullspace else np.array ([], dtype = int))

def breeds2mp (breeds, subgroup):
    """
    Enter an array of breeds and a subgroup, 
    returns the corresponding array of breeds in the minimal prime subgroup, 
    and the minimal prime subgroup itself. 
    """
    subgroup2mp = relative_basis_matrix (subgroup)
    breeds_mp = canonicalize ( #NOTE: antinullspace can introduce contorsion
        antinullspace (subgroup2mp @ nullspace (breeds)))
    return breeds_mp, subgroup_mp

# annotation functions

def bra (covector):
    return "<" + " ".join (map (str, np.trim_zeros (covector, trim = "b"))) + "]"

def ket (vector):
    return "[" + " ".join (map (str, np.trim_zeros (vector, trim = "b"))) + ">"

def show_monzo_list (monzos, subgroup):
    """
    Takes an array of monzos and show them in a readable manner. 
    Used to display comma bases and eigenmonzo bases. 
    """
    for entry in monzos.T:
        monzo_str = ket (entry)
        if subgroup.just_tuning_map () @ np.abs (entry) < 53: # shows the ratio for those < ~1e16
            ratio = monzo2ratio (entry, subgroup)
            print (monzo_str, "(" + ratio.__str__ () + ")")
        else:
            print (monzo_str)
