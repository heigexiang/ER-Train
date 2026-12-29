"""Oobleck-style contiguous pipeline templates for a single lost worker."""


def stage_costs(plan):
    """Estimate decoder and output-head work per token for each logical stage."""
    m = plan.model
    layer = 8 * m.hidden**2 + 6 * m.hidden * m.ffn + 4 * m.length * m.hidden
    bounds = plan.boundaries
    costs = [layer * (b - a) for a, b in zip(bounds, bounds[1:])]
    costs[-1] += 2 * m.hidden * m.vocab
    return costs


def template_owners(row, lost, costs):
    """Minimize peak work, then moved work, while preserving rank order."""
    if lost not in row:
        return list(row)
    live = [s for s in row if s != lost]

    # With one loss and no idle survivors, exactly one worker gets two
    # consecutive stages. All other workers run one logical stage each.
    def candidate(i):
        owners = live[:i] + [live[i]] + live[i:]
        peak = max(max(costs), costs[i] + costs[i + 1])
        moved = sum(c for c, old, new in zip(costs, row, owners, strict=True) if old != new)
        return peak, moved, owners

    return min(candidate(i) for i in range(len(live)))[2]


def allocate_microbatches(plan, lost):
    """Balance the two template types while holding the global batch fixed."""
    failed = lost // plan.pp
    costs = stage_costs(plan)
    owners = plan.owners(failed, lost)
    loads = dict.fromkeys(owners, 0)
    for slot, cost in zip(owners, costs, strict=True):
        loads[slot] += cost
    intact_peak, reduced_peak = max(costs), max(loads.values())
    normal = plan.model.microbatches
    total = normal * plan.dp
    # Each pipeline gets at least one microbatch per physical stage. All
    # intact replicas share a count. The fill cost is common to both layouts.
    upper = (total - len(loads)) // (plan.dp - 1)

    def schedule(h):
        reduced = total - (plan.dp - 1) * h
        latency = max((h - 1) * intact_peak, (reduced - 1) * reduced_peak)
        return latency, abs(h - normal), h, reduced

    _, _, intact, reduced = min(schedule(h) for h in range(plan.pp, upper + 1))
    return [reduced if r == failed else intact for r in range(plan.dp)]
