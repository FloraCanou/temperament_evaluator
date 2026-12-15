import numpy as np
from lib.te_common import *
from lib.te_temperament_measures import *
from lib.te_equal import *
from lib.te_lattice import *

# set precision here
np.set_printoptions (precision = 4)

# basic usages

## to construct a temperament
## we're showing septimal magic here
temp = Temperament (
    Subgroup.from_ratios ([2, 3, 5, 7]), 
    Subgroup.from_ratios (["225/224", "245/243"])) 

## to find the canonical subgroup mapping and comma basis for the temperament
temp.mapping
temp.comma_basis

## to tune the temperament
### cte tuning
temp.tune (constraint = Subgroup.from_ratios ([2])) 

### cwe a.k.a. ke tuning
temp.tune (norm = Norm (skew = 1), constraint = Subgroup.from_ratios ([2])) 

### pote tuning
temp.tune (destretch = Ratio (2, 1)) 

## to find the temperament measures
temp.temperament_measures (ntype = "sintel") 

## to find the wedgie for the temperament
temp.wedgie ()

## to find the optimal GPV sequence for the temperament
et_sequence (temp, cond = "error", search_range = 300)

# alternative ways to construct temperaments

## to construct a temperament from equal temperaments
### squares
temp = et_construct (["14c", "17c"], Subgroup.from_ratios ([2, 3, 5, 7]))
temp.temperament_measures (ntype = "sintel")

### bps
temp = et_construct (["b4", "b13"], Subgroup.from_ratios ([3, 5, 7]))
temp.temperament_measures (ntype = "sintel")

## to construct a temperament from a subgroup mapping
### squares
temp = Temperament.from_mapping (np.array ([[1, -1, -8, -3], [0, 4, 16, 9]]), 
    domain = Subgroup.from_ratios ([2, 3, 5, 7]))
temp.temperament_measures (ntype = "sintel")

## to construct a temperament from a subgroup comma basis
### bps
temp = Temperament.from_comma_basis (np.column_stack ([[-5, 1, 2]]), 
    domain = Subgroup.from_ratios ([3, 5, 7]))
temp.temperament_measures (ntype = "sintel")

# lattice-related functions

## this is mainly used to find the octave-equivalent interval temperamental complexity spectrum
## to do this, we need to call temperamental_complexity_spectrum with a temp and monzo array
## here we're demonstrating with tridecimal history
temp = Temperament (
    Subgroup.from_ratios ([2, 3, 5, 7, 11, 13]), 
    Subgroup.from_ratios (["364/363", "441/440", "676/675"]))
temperamental_complexity_spectrum (
    temp, diamond_monzos_gen (15, eq = 2, comp = False), oe = True)
