"""Thin compatibility entry point; implementation lives in experiments."""
from aidc.common.experiment_runner import run_experiment

if __name__ == '__main__':
    run_experiment('report_ieee33_pcc_limits_v1')
