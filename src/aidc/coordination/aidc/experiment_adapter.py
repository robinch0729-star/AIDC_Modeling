"""Translate existing experiment dictionaries into scheduler arguments.

This preserves the v1--v3 ESS--TES runner contract, without adding a controller,
changing storage parameters, or deriving PCC caps from a network.
"""

from .ess_tes_scheduler import solve_joint_schedule


def solve(rows, cap, tes, legacy, cfg, strategy, ess=None):
    return solve_joint_schedule(
        rows, cap, tes, legacy, ess or cfg['ess'], dt_h=cfg['step_s']/3600,
        initial_tes_soc=cfg['initial_soc'], terminal_tes_soc=cfg['terminal_soc'],
        initial_ess_soc=cfg['initial_soc'], terminal_ess_soc=cfg['terminal_soc'],
        cop=cfg['cop'], use_tes=strategy['use_tes'], use_ess=strategy['use_ess'],
        objective=cfg['objective'], time_limit_s=cfg['time_limit_s'])
