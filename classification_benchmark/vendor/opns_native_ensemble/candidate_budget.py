"""Candidate-count signatures for deduplicating equivalent rho settings."""
import math


def budget_signature(n_features, pair_pool_size, c_param, rho):
    J=min(max(2,math.ceil(c_param*math.sqrt(n_features))),n_features+pair_pool_size)
    pairs=min(pair_pool_size,J-1,max(1,math.floor(rho*J))) if rho>0 and pair_pool_size>0 and J>=2 else 0
    axes=min(n_features,J-pairs)
    return axes,pairs


def unique_rho_configurations(n_features,pair_pool_size,c_param,values=(0.,.25,.5,.75,1.)):
    groups={}
    for rho in values:
        signature=budget_signature(n_features,pair_pool_size,c_param,rho)
        groups.setdefault(signature,[]).append(rho)
    return [{"rho":values[0],"equivalent_rho":values,"axis_slots":signature[0],"pair_slots":signature[1]} for signature,values in groups.items()]
