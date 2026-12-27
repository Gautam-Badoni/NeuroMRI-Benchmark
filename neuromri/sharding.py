"""Dependency-free invariants for distributed sampling and normalization."""
def exact_indices(count,rank,world):
    if count<0 or world<1 or not 0<=rank<world:
        raise ValueError("Invalid dataset count/rank/world")
    return range(rank,count,world)

def global_grad_scale(world,global_denominator):
    if world<1 or global_denominator<=0:
        raise ValueError("Invalid world size or loss denominator")
    return world/global_denominator
