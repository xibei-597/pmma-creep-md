"""Concrete scientific configuration and implementation dependencies for recovery."""
from pathlib import Path
import hashlib
import inspect
import json
import sys
import numpy as np
import scipy
import backbone as B
import analysis_stats as S
P=B.P


def snapshot(c):
    strain_path=P.ROOT/'cross_condition_mechanism_step5_v1/strain_comparison_protocol.json'
    strain=json.loads(strain_path.read_text(encoding='utf-8'))
    files=[Path(__file__),Path(B.__file__),B.HERE/'src/geometry.py',P.HERE/'pipeline.py',Path(P.SG.__file__),Path(P.BG.__file__),
           P.ROOT/'cross_condition_mechanism_step5_v1/tables/condition_registry.csv',strain_path,B.HERE/'PROTOCOL.md']
    result={'method':'all50-integration-v3-json-stable','condition':P.condition(c),
        'stage_windows_ps':P.stage_windows(c),'backbone_edges_index0':B.EDGES.tolist(),
        'increments_ps':[2,10],'association_interval_ps':10,'lags_ps':list(range(-20,21,2)),
        'association_endpoint_minimum_ps':30,'equal_strain_reference_minimum_ps':20,
        'spatial_mismatch_exclude_adjacent_sites':3,'strain_protocol':strain,
        'segment_assignment':'anchor left-closed/right-open; final segment closed',
        'finite_cooperation_policy':'all three components must be finite on the same site interval',
        'files':{str(p):P.fingerprint(p,True) for p in files},
        'circular_difference_source_sha256':hashlib.sha256(inspect.getsource(P.SG.cdiff).encode()).hexdigest(),
        'summary_function_sha256':{name:hashlib.sha256(inspect.getsource(getattr(S,name)).encode()).hexdigest()
                                   for name in ('finite_mean','correlation')},
        'versions':{'numpy':np.__version__,'scipy':scipy.__version__,'python':sys.version}}
    return P.clean(result)


def unchanged(value,c):
    if snapshot(c)!=value:raise ValueError('Analysis configuration/dependency changed during computation')
