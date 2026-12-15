# © 2020-2026 Flora Canou
# This work is licensed under the GNU General Public License version 3.

import math, warnings
import numpy as np
from scipy import linalg
from . import te_common as te

def temperamental_norm (temp, monzo, norm = te.Norm (), oe = False, show = True): 
    """Takes a temperament and a monzo, returns the monzo's temperamental norm. """
    mapping_c = temp.mapping[1:] if oe else temp.mapping # formal-octave equivalence
    mapping_x = norm.val_transform (mapping_c, temp.domain)
    projection_x = linalg.pinv (mapping_x) @ mapping_x
    monzo_x = norm.interval_transform (monzo, temp.domain)
    res = np.sqrt (monzo_x.T @ projection_x @ monzo_x)
    if show: 
        ratio = te.monzo2ratio (monzo)
        print (f"{ratio}\t {res}")
    return res

def temperamental_complexity_spectrum (temp, monzos, norm = te.Norm (), oe = True):
    """Takes a temperament and an array of monzos, displays the temperamental norms."""
    spectrum = [[monzos[:, i], temperamental_norm (
        temp, monzos[:, i], norm, oe, show = False)] for i in range (monzos.shape[1])]
    spectrum.sort (key = lambda k: k[1])

    if oe:
        print ("\nOctave-equivalent complexity spectrum: ")
    else:
        print ("\nComplexity spectrum: ")
    for entry in spectrum:
        ratio = te.monzo2ratio (entry[0])
        print (f"{ratio}\t{entry[1]:.3f}")

def diamond_monzos_gen (limit, eq = None, excl = [], comp = True, sort = None):
    """
    Enter a limit and an equave, returns an array of monzos
    for the corresponding tonality diamond. 
    """
    excl = te._as_list (excl)
    ratio_list = []
    for num in range (1, limit + 1):
        if num in excl or eq and num % eq == 0:
            continue
        for den in range (1, num + 1):
            if (den in excl or eq and den % eq == 0 
                    or math.gcd (num, den) != 1):
                continue
            ratio = te.Ratio (num, den)
            if eq: 
                ratio_list.append (ratio.eq_reduce (eq))
                if comp: 
                    ratio_list.append (ratio.eq_reduce (eq).eq_complement (eq))
            else: 
                ratio_list.append (ratio)
                
    if sort == "size":
        ratio_list.sort ()
    return np.column_stack (te._pad_vector_list (
        [te.ratio2monzo (entry) for entry in ratio_list]))
