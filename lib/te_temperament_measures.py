# © 2020-2026 Flora Canou
# This work is licensed under the GNU General Public License version 3.

import itertools, math, re, warnings
import numpy as np
from scipy import linalg
from . import te_common as te

class Temperament:
    """Regular temperament profile. """
    # NOTE: "map" is a reserved word

    def __init__ (self, domain, kernel, *, normalize = True, saturate = True):
        if normalize: 
            self._domain = te.Subgroup (domain.basis_matrix)
            self._kernel = te.Subgroup (domain.reconstruct (te.canonicalize (
                te.relative_basis_matrix (kernel, domain), saturate = saturate, axis = te.AXIS.COL)))
        else: 
            self._domain = domain
            self._kernel = kernel

    @property
    def domain (self): 
        return self._domain

    @property
    def kernel (self): 
        return self._kernel

    @property
    def mapping (self): 
        """Returns the subgroup (domain-to-kernel) mapping. """
        return te.canonicalize (self._domain.restrict (self._kernel.cokernel ()))

    @property
    def comma_basis (self): 
        """Returns the subgroup (kernel-to-domain) comma basis. """
        return te.canonicalize (
            te.relative_basis_matrix (self._kernel, self._domain), axis = te.AXIS.COL)

    @classmethod
    def from_mapping (cls, mapping, domain = None): 
        """Constructs a temperament from subgroup (domain-to-kernel) mapping. """
        if domain is None: 
            domain = te.Subgroup (np.eye (np.asarray (mapping).shape[-1], dtype = int))
        
        kernel = te.Subgroup (domain.reconstruct (te.nullspace (mapping)), normalize = False)
        return cls (domain, kernel)
    
    @classmethod
    def from_comma_basis (cls, comma_basis, domain = None):
        """Constructs a temperament from subgroup (kernel-to-domain) comma basis. """
        if domain is None: 
            domain = te.Subgroup (np.eye (np.asarray (comma_basis).shape[0], dtype = int))
        
        kernel = te.Subgroup (domain.reconstruct (comma_basis), normalize = False)
        return cls (domain, kernel)
    
    @classmethod
    def from_comma_space (cls, commas, target = None):
        """
        Constructs a temperament from its kernel. 
        Deprecated since v2.0.0. Construct the temperament directly. 
        """
        warnings.warn ("`Temperament.from_comma_space` is deprecated. " \
            "Construct the temperament directly. ", FutureWarning)
        if target is None: 
            target = te.Subgroup (np.eye (np.asarray (commas).shape[0], dtype = int))
        
        return cls (target, commas)

    @staticmethod
    def __check_sym (order):
        """Checks the applicability and availability of the symbolic solver."""
        if order == 2:
            try:
                global te_sym
                from . import te_symbolic as te_sym
            except ImportError:
                warnings.warn ("Cannot import module te_symbolic.py. Using main optimizer. ")
                return False
            return True
        else:
            warnings.warn ("Condition for symbolic solution not met. Using main optimizer. ")
            return False

    def __show_header (self, norm = None, mode_text = None, enforce_text = None, ntype = None):
        print (f"\nDomain: {self.domain}", f"Kernel: {self.kernel}", 
            f"Mapping: \n{self.mapping}", sep = "\n")

        if norm: 
            if norm.wstrength == 0:
                weight_text = "equilateral"
            else:
                if norm.wmode == 1: 
                    weight_text = "weil" if norm.skew == 1 else "tenney"
                    if norm.wstrength != 1: 
                        weight_text += f"[{norm.wstrength}]"
                elif norm.wmode == 0:
                    weight_text = "wilson"
                    if norm.wstrength != 1: 
                        weight_text += f"[{norm.wstrength}]"
                else: 
                    weight_text = f"tenney-wilson[{norm.wmode}, {norm.wstrength}]"
            
            if norm.skew != 0 and not (norm.wmode == 1 and norm.skew == 1):
                skew_text = "skewed"
                if norm.skew != 1:
                    skew_text += f"[{norm.skew}]"
                transformer_text = "-".join ((skew_text, weight_text))
            else:
                transformer_text = weight_text

            order_dict = {1: "chebyshevian", 2: "euclidean", np.inf: "manhattan"}
            try:
                order_text = order_dict[norm.order]
            except KeyError:
                order_text = f"L{norm.order}"
            norm_text = "-".join ((transformer_text, order_text))

            print ("Norm: " + norm_text)
        if mode_text:
            print ("Mode: " + mode_text)
        if enforce_text:
            print ("Enforcement: " + enforce_text)
        if ntype:
            print ("Normalizer: " + ntype.lower ())
        return

    def form (self, ftype = "none"):
        """
        Returns the mapping renormalized to various forms. 
        \"none\": 
            does nothing. 
        \"flip\": 
            flips negative generators. 
        \"shift\": 
            shifts negative generators, but
            flips negative generators if they are (c - p)-sheared, 
            where c is the cot and p is the ploid. 
        \"reduce\": 
            equave-reduces all generators. 
        \"flip-reduce\": 
            flips negative generators. 
            then equave-reduces all generators. 
        \"shift-reduce\": 
            shifts negative generators, but
            flips negative generators if they are (c - p)-sheared, 
            where c is the cot and p is the ploid. 
            then equave-reduces all generators. 
        """

        def __fx (breeds, tuning_map):
            """
            Returns the fast approximate generator map in octaves.
            The mapping must be in HNF. 
            """
            cols = [next (j for j, bj in enumerate (breeds[i]) if bj != 0) for i in range (breeds.shape[0])]
            return tuning_map[cols] @ linalg.inv (breeds[:, cols])

        def __flip (breeds, tuning_map): 
            gen = __fx (breeds, just_tuning_map)
            for i, gi in enumerate (gen):
                if gi < 0:
                    breeds[i] *= -1
            return breeds

        def __shift (breeds, tuning_map): 
            # to determine when to flip
            # we define a generalized ploidacot that works for any rank & subgroup
            # * ploid: number of periods per formal equave
            #   which equals the first entry of the mapping
            # * cot: number of generators to reach the current formal prime
            #   which equals the first nonzero entry of the current row
            # * shear: number of periods added to the equave-reduced formal prime
            #   to reach the stack of generators, modulo cot
            # to perform period shift on the mapping
            # we add to the first row the current row 
            # times the number of whole periods the generator has
            gen = __fx (breeds, tuning_map)
            ploid = breeds[0][0]
            for i, _ in enumerate (gen[1:], start = 1): 
                cot = next (bj for bj in breeds[i] if bj != 0)
                shear = ((cot*gen[i]//gen[0]).astype (int) 
                    - (tuning_map[i] % tuning_map[0]//gen[0]).astype (int)) % cot
                if gen[i] < 0:
                    if shear == cot - ploid: 
                        breeds[i] *= -1
                    else:
                        breeds[0] += breeds[i]*(gen[i]//gen[0]).astype (int)
            return breeds

        def __reduce (breeds, tuning_map): 
            # to perform equave reduction on the mapping
            # we add to the first row the current row
            # times the number of periods of the number of whole equaves the generator has
            gen = __fx (breeds, tuning_map)
            for i, _ in enumerate (gen[1:], start = 1):
                breeds[0] += breeds[i]*breeds[0][0]*(gen[i]//tuning_map[0]).astype (int)
            return breeds

        mapping = self.mapping.copy ()
        just_tuning_map = self.domain.just_tuning_map ()
        match ftype.lower ():
            case "none":
                pass
            case "flip":
                mapping = __flip (mapping, just_tuning_map)
            case "shift":
                mapping = __shift (mapping, just_tuning_map)
            case "reduce":
                mapping = __reduce (mapping, just_tuning_map)
            case "flip-reduce":
                mapping = __flip (mapping, just_tuning_map)
                mapping = __reduce (mapping, just_tuning_map)
            case "shift-reduce":
                mapping = __shift (mapping, just_tuning_map)
                mapping = __reduce (mapping, just_tuning_map)
            case _:
                warnings.warn ("form not supported, using default (\"none\"). ")
                return self.form ("none")
        return mapping

    def tune (self, optimizer = "main", norm = te.Norm (), inharmonic = False, 
            constraint = None, destretch = None, ftype = None): 
        """Gives the tuning. Calls either wrapper_main or wrapper_sym. """

        # check optimizer applicability and availability
        if optimizer.lower () == "sym" and not self.__check_sym (norm.order):
            return self.tune (optimizer = "main", norm = norm, inharmonic = inharmonic, 
                constraint = constraint, destretch = destretch, ftype = ftype)

        # get the text for enforcement & subgroup interpretation mode
        cons_text = constraint.__str__ () + "-constrained" if constraint else ""
        des_text = destretch.__str__ () + "-destretched" if destretch else ""
        if cons_text or des_text: 
            enforce_text = " ".join (filter (None, [cons_text, des_text]))
        else: 
            enforce_text = "none"
        if (self.domain.is_prime ()
                or norm.wmode == 1 and norm.wstrength == 1 and self.domain.is_power ()):
            mode_text = "trivial -- inharmonic and subgroup tunings are identical"
        else:
            mode_text = "inharmonic tuning" if inharmonic else "subgroup tuning"

        # show the header
        self.__show_header (norm = norm, mode_text = mode_text, enforce_text = enforce_text)

        # get the specified form
        if ftype:
            mapping = self.form (ftype)
            print ("The generators will be found for the following mapping form:", 
                mapping, sep = "\n")
        else:
            mapping = self.mapping

        # start optimization
        if optimizer.lower () == "main":
            from . import te_optimizer as te_opt
            gen, tempered_tuning_map, error_map = te_opt.wrapper_main (
                mapping, target = self.domain, norm = norm, inharmonic = inharmonic, 
                constraint = constraint, destretch = destretch)
        elif optimizer.lower () == "sym":
            gen, tempered_tuning_map, error_map = te_sym.wrapper_sym (
                mapping, target = self.domain, norm = norm, inharmonic = inharmonic, 
                constraint = constraint, destretch = destretch)

        return gen, tempered_tuning_map, error_map

    def optimize (self, optimizer = "main", norm = te.Norm (), inharmonic = False, 
            constraint = None, destretch = None, ftype = None): 
        """Alias of Temperament.tune. Deprecated since v2.0.0. """
        warnings.warn ("Temperament.optimize, Temperament.optimise, Temperament.analyse, " \
            "and Temperament.analyze are deprecated. Use Temperament.tune instead. ", 
            FutureWarning)
        return self.tune (optimizer, norm, inharmonic, constraint, destretch, ftype)

    optimise = optimize
    analyse = optimize
    analyze = optimize

    def wedgie (self, norm = te.Norm (wmode = 0, wstrength = 0), show = True):
        """
        Returns and displays the wedgie for the temperament. 
        Similar to breeds2wedgie but supports transformation, 
        useful for computational purposes. 
        """
        wedgie = self.__wedgie (self.mapping, self.domain, norm)

        # normalize for a positive first entry
        # unneeded if the mapping is in canonical form
        if wedgie.flat[0] < 0:
            wedgie *= -1

        # convert to integer type if possible
        wedgie_rd = np.rint (wedgie)
        if np.allclose (wedgie, wedgie_rd, rtol = 0, atol = 1e-6):
            wedgie = wedgie_rd.astype (int)
        
        if show:
            print (f"Wedgie: {wedgie}", sep = "\n")
        
        return wedgie

    @classmethod
    def __wedgie (cls, subgroup_breeds, subgroup, norm): 
        subgroup_breeds_x = norm.val_transform (subgroup_breeds, subgroup)
        r, d = subgroup_breeds_x.shape #rank and dimensionality
        combinations = itertools.combinations (range (d), r)
        return np.array ([linalg.det (subgroup_breeds_x[:, entry]) 
            for entry in combinations], ndmin = r)

    def show (self):
        """Displays the domain and kernel. """
        print (f"Domain: {self.domain}", f"Kernel: {self.kernel}", sep = "\n")

    def complexity (self, ntype = "breed", norm = te.Norm (), inharmonic = False):
        """
        Returns the temperament's complexity, 
        nondegenerate subgroup temperaments supported. 
        """
        do_inharmonic = (inharmonic or self.domain.is_prime ()
            or norm.wmode == 1 and norm.wstrength == 1 and self.domain.is_power ())
        if not do_inharmonic and te.relative_index (self.domain) == np.inf:
            raise ValueError ("this measure is only defined on nondegenerate subgroups. ")
        
        return self.__complexity (self.mapping, self.domain, ntype, norm, do_inharmonic)

    @classmethod
    def __complexity (cls, subgroup_breeds, subgroup, ntype, norm, inharmonic):
        if inharmonic:
            index = 1
            subgroup_breeds_c, subgroup_c = subgroup_breeds, subgroup
        else: 
            index = te.relative_index (subgroup)
            subgroup_breeds_c, subgroup_c = te.breeds2mp (subgroup_breeds, subgroup)
        r, d = subgroup_breeds_c.shape #rank and dimensionality

        if norm.order == 2: #for euclidean norms, more performant
            subgroup_breeds_x = norm.val_transform (subgroup_breeds_c, subgroup_c)
            complexity = np.sqrt (linalg.det (subgroup_breeds_x @ subgroup_breeds_x.T))
        else:
            complexity = linalg.norm (
                cls.__wedgie (subgroup_breeds_c, subgroup_c, norm).squeeze (), 
                ord = norm.order)
        
        complexity /= index
        
        match ntype.lower ():
            case "breed": # Graham Breed's RMS (default)
                complexity *= 1/(d**r)**(1/norm.order)
            case "smith": # Gene Ward Smith's RMS
                complexity *= 1/(math.comb (d, r))**(1/norm.order)
            case "sintel": # Sintel
                complexity *= 1/linalg.det (norm.val_transform (np.eye (d), subgroup)[:,:d])**(r/d)
            case "none":
                pass
            case _:
                warnings.warn ("normalizer not supported, using default (\"breed\"). ")
                return cls.__complexity (subgroup_breeds, subgroup, "breed", norm, inharmonic)
        
        return complexity

    def error (self, ntype = "breed", norm = te.Norm (), inharmonic = False, 
            scalar = te.SCALAR.CENT): # in cents by default
        """
        Returns the temperament's error, i.e. inherent inaccuracy 
        regardless of the actual tuning, all subgroup temperaments supported. 
        """
        do_inharmonic = (inharmonic or self.domain.is_prime ()
            or norm.wmode == 1 and norm.wstrength == 1 and self.domain.is_power ())
        
        return self.__error (self.mapping, self.domain, ntype, norm, do_inharmonic, scalar)

    @classmethod
    def __error (cls, subgroup_breeds, subgroup, ntype, norm, inharmonic, scalar):
        if inharmonic: 
            subgroup_breeds_c, subgroup_c = subgroup_breeds, subgroup
        else: 
            subgroup_breeds_c, subgroup_c = te.breeds2mp (subgroup_breeds, subgroup)
        r, d = subgroup_breeds_c.shape #rank and dimensionality
        just_tuning_map_c = subgroup_c.just_tuning_map (scalar)

        if norm.order == 2: #for euclidean norms, more performant
            just_tuning_map_x = norm.val_transform (just_tuning_map_c, subgroup_c)
            subgroup_breeds_x = norm.val_transform (subgroup_breeds_c, subgroup_c)
            error_map_x = (just_tuning_map_x @ linalg.pinv (subgroup_breeds_x) @ subgroup_breeds_x
                - just_tuning_map_x)
            error = np.sqrt (error_map_x @ error_map_x.T) #equivalent to linalg.norm (error_map_x)
        else:
            from . import te_optimizer as te_opt
            _, _, error_map_c = te_opt._optimizer_main (subgroup_breeds_c, subgroup_c, 
                norm = norm, constraint = None, destretch = None, show = False)
            error_map_c *= scalar / te.SCALAR.CENT #optimizer always returns values in cents
            error_map_x = norm.val_transform (error_map_c, subgroup_c)
            error = linalg.norm (error_map_x, ord = norm.order)
        
        match ntype.lower (): 
            case "breed": # Graham Breed's RMS (default)
                error *= 1/d**(1/norm.order)
            case "smith": # Gene Ward Smith's RMS
                try:
                    error *= ((r + 1)/(d - r))**(1/norm.order)
                except ZeroDivisionError:
                    error = np.nan
            case "sintel": # hybrid Sintel
                # an extra factor of 1/(d**(1/norm.order)) is added here
                # which isn't in Sintel's original formula
                # this factor will be canceled out in logflat badness
                # when we divide it by the norm of jtm
                error *= 1/(d**(1/norm.order)
                    * linalg.det (norm.val_transform (np.eye (d), subgroup)[:,:d])**(1/d))
            case "none":
                pass
            case _:
                warnings.warn ("normalizer not supported, using default (\"breed\"). ")
                return cls.__error (subgroup_breeds, subgroup, "breed", norm, inharmonic, scalar)
        return error

    def badness (self, ntype = "breed", norm = te.Norm (), inharmonic = False, 
            logflat = False, scalar = te.SCALAR.OCTAVE): #in octaves by default

        do_inharmonic = (inharmonic or self.domain.is_prime ()
            or norm.wmode == 1 and norm.wstrength == 1 and self.domain.is_power ())
        if not do_inharmonic and te.relative_index (self.domain) == np.inf:
            raise ValueError ("this measure is only defined on nondegenerate subgroups. ")

        return self.__badness (self.mapping, self.domain, ntype, norm, do_inharmonic, logflat, scalar)

    @classmethod
    def __badness (cls, subgroup_breeds, subgroup, ntype, norm, inharmonic, logflat, scalar):

        def __norm_jtm (norm, scalar): 
            """Finds the norm of the just tuning map for Sintel's scheme."""
            if norm.wmode == 1 and norm.wstrength == 1: 
                return 1/linalg.det (norm.val_transform (np.eye (d), subgroup)[:,:d])**(1/d)
            else: 
                just_tuning_map = subgroup.just_tuning_map (scalar)
                just_tuning_map_x = norm.val_transform (just_tuning_map, subgroup)
                return linalg.norm (just_tuning_map_x, ord = norm.order) / (d**(1/norm.order) 
                    * linalg.det (norm.val_transform (np.eye (d), subgroup)[:,:d])**(1/d))

        if logflat: 
            r, d = subgroup_breeds.shape #rank and dimensionality
            try: 
                complexity_exp = d/(d - r)
            except ZeroDivisionError: 
                return np.nan
            match ntype.lower ():
                case "sintel":
                    jtm_coefficient = 1/__norm_jtm (norm, scalar)
                case "breed" | "smith" | "none":
                    jtm_coefficient = 1
                case _:
                    warnings.warn ("normalizer not supported, using default (\"breed\"). ")
                    return __badness (subgroup_breeds, subgroup, "breed", norm, inharmonic, logflat, scalar)
        else: 
            complexity_exp = 1
            jtm_coefficient = 1
        
        return jtm_coefficient * (cls.__error (subgroup_breeds, subgroup, ntype, norm, inharmonic, scalar)
            * cls.__complexity (subgroup_breeds, subgroup, ntype, norm, inharmonic)**complexity_exp)

    def temperament_measures (self, ntype = "breed", norm = te.Norm (), inharmonic = False, 
            error_scale = te.SCALAR.CENT, badness_scale = te.SCALAR.OCTAVE):
        """Displays all the temperament measures."""

        do_inharmonic = (inharmonic or self.domain.is_prime ()
            or norm.wmode == 1 and norm.wstrength == 1 and self.domain.is_power ())
        if not do_inharmonic and te.relative_index (self.domain) == np.inf:
            raise ValueError ("this measure is only defined on nondegenerate subgroups. ")

        def unit_symbol (scale):
            match scale: 
                case te.SCALAR.OCTAVE: 
                    return "oct"
                case te.SCALAR.CENT: 
                    return "¢"
                case _:
                    return f"oct/{scale}"

        self.__show_header (norm = norm, ntype = ntype)
        subgroup_breeds, subgroup = self.mapping, self.domain
        complexity = self.__complexity (subgroup_breeds, subgroup, ntype, norm, do_inharmonic)
        error = self.__error (subgroup_breeds, subgroup, ntype, norm, do_inharmonic, error_scale)
        simple_badness = self.__badness (subgroup_breeds, subgroup, ntype, norm, do_inharmonic, False, badness_scale)
        logflat_badness = self.__badness (subgroup_breeds, subgroup, ntype, norm, do_inharmonic, True, badness_scale)
        print (f"Complexity: {complexity:.6f}",
            f"Error: {error:.6f} ({unit_symbol (error_scale)})",
            f"Badness (simple): {simple_badness:.6f} ({unit_symbol (badness_scale)})",
            f"Badness (logflat): {logflat_badness:.6f} ({unit_symbol (badness_scale)})", 
            sep = "\n")

    def __str__ (self):
        """Returns its dot notation."""
        return "(" + self.domain.__str__ () + ")/(" + self.kernel.__str__ () + ")"

def breeds2wedgie (breeds): 
    """
    Takes a mapping, returns the corresponding wedgie. 
    Use Temperament.wedgie if you need transformation. 
    """
    breeds = np.asarray (breeds)
    if not np.issubdtype (breeds.dtype, np.integer): 
        raise TypeError ("Non-integer input.")
    
    r, d = breeds.shape #rank and dimensionality
    combinations = itertools.combinations (range (d), r)
    wedgie = np.array ([linalg.det (breeds[:, entry]) for entry in combinations], ndmin = r)

    # normalize for a positive first entry
    # unneeded if the mapping is in canonical form
    if wedgie.flat[0] < 0:
        wedgie *= -1

    # convert to integer type if possible
    wedgie_rd = np.rint (wedgie)
    if np.allclose (wedgie, wedgie_rd, rtol = 0, atol = 1e-6):
        wedgie = wedgie_rd.astype (int)
    
    return wedgie

def wedgie2breeds (wedgie): 
    """
    Takes a wedgie, returns the corresponding mapping if decomposable, 
    or None otherwise. Gene Ward Smith's algorithm.
    """
    wedgie = np.asarray (wedgie)
    if not np.issubdtype (wedgie.dtype, np.integer): 
        raise TypeError ("Non-integer input.")
    
    def inversion_count (a): 
        """
        Returns the number of inversions in an array, 
        which equals the number of swaps required to sort it. 
        https://stackoverflow.com/a/20990301
        """
        length = len (a)
        count = 0  
        for i in range (length - 1):
            for j in range (i + 1, length):
                if a[i] > a[j]:
                    count += 1
        return count
    
    # check contorsion
    if np.gcd.reduce (wedgie.flat) != 1: 
        return None

    # find the rank r and dimensionality d
    r = wedgie.ndim
    length = len (wedgie.flat)
    for d in itertools.count (start = r): 
        length_current = math.comb (d, r)
        if length_current == length: 
            break
        elif length_current > length: 
            raise ValueError ("invalid length for the rank. ")
    
    # gene's b and c, converted to tuples
    # so that they will reset themselves on the beginning of each loop
    combinations = tuple (itertools.combinations (range (d), r))
    subcombinations = tuple (itertools.combinations (range (d), r - 1))

    # main algorithm
    breeds = np.zeros ((len (subcombinations), d), dtype = int)
    for i, si in enumerate (subcombinations): 
        for j in range (d): 
            if j in si: 
                continue
            
            appended_index = (*si, j)
            sign = 1 if inversion_count (appended_index) % 2 == 0 else -1
            k = combinations.index (tuple (sorted (appended_index)))
            breeds[i][j] = sign*wedgie.flat[k]
    
    breeds = te.canonicalize (breeds)
    return breeds if breeds.shape == (r, d) else None
