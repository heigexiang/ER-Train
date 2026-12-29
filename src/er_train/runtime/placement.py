"""Logical roles outlive physical ranks. Parallel mesh arithmetic is explicit."""

from dataclasses import dataclass


def place_roles(roles, slots, max_roles, previous=None):
    if roles < 1 or not slots or len(set(slots)) != len(slots) or max_roles < 1:
        raise ValueError("invalid placement inputs")
    if len(slots) > roles or len(slots) * max_roles < roles:
        raise RuntimeError("insufficient role capacity or idle workers")
    counts = {slot: 0 for slot in slots}
    mapping = {}
    previous = previous or {}
    for role in range(roles):
        slot = previous.get(str(role))
        if slot in counts and counts[slot] < max_roles:
            mapping[str(role)] = slot
            counts[slot] += 1
    for role in range(roles):
        if str(role) not in mapping:
            slot = min(slots, key=lambda item: (counts[item], slots.index(item)))
            if counts[slot] >= max_roles:
                raise RuntimeError("role capacity exceeded")
            mapping[str(role)] = slot
            counts[slot] += 1
    return mapping


@dataclass(frozen=True)
class ParallelMesh:
    dp: int
    pp: int
    tp: int
    ep: int = 1
    expert_tp: int = 1

    @property
    def world(self):
        return self.dp * self.pp * self.tp

    def validate(self, experts=8, hidden=128, heads=8, layers=8):
        values = (self.dp, self.pp, self.tp, self.ep, self.expert_tp)
        if min(values) < 1:
            raise ValueError("mesh dimensions must be positive")
        # Dense and expert meshes reuse the same devices in each PP stage.
        # EP is not an extra independent multiplier of world size.
        if (self.dp * self.tp) % (self.ep * self.expert_tp):
            raise ValueError("expert mesh does not factor the dense stage mesh")
        if (
            experts % self.ep
            or hidden % self.tp
            or hidden % self.expert_tp
            or heads % self.tp
            or layers % self.pp
        ):
            raise ValueError("model divisibility is incompatible with this baseline mesh")
        return {"world": self.world, "expert_dp": self.dp * self.tp // (self.ep * self.expert_tp)}


def choose_pipeline_mesh(workers, initial_pp, logical_roles, layers, initial=False):
    candidates = [initial_pp] if initial else [initial_pp, *range(workers, 0, -1)]
    for pp in candidates:
        if 1 <= pp <= layers and workers % pp == 0 and workers // pp <= logical_roles:
            return workers // pp, pp
    raise ValueError("remaining workers cannot form a supported dense DP/PP mesh")
