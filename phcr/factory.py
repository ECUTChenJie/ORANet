"""Architecture dispatch. Missing arch preserves the original R3 construction."""
from .model import PHCRConfig,PHCRNet,count_parameters
from .model_x import PHCRXConfig,PHCRNetX,count_parameters_x
from .model_z import PHCRZConfig,PHCRNetZ,count_parameters_z
from .model_n import PHCRNConfig,PHCRNetN,count_parameters_n

def is_n(spec):return any(k.startswith(('nsb','sut')) for k in spec.get('model',{}))

def is_z(spec):return any(k.startswith('z_') for k in spec.get('model',{}))

def config_for(spec):
    if is_n(spec):return PHCRNConfig.from_dict(spec['model'])
    if is_z(spec):return PHCRZConfig.from_dict(spec['model'])
    arch=spec.get('arch','r3')
    if arch not in ['r3','x']:raise ValueError('unknown architecture '+str(arch))
    return (PHCRXConfig if arch=='x' else PHCRConfig).from_dict(spec.get('model',{}))

def build_model(spec):
    cfg=config_for(spec)
    if is_n(spec):return PHCRNetN(cfg)
    if is_z(spec):return PHCRNetZ(cfg)
    return PHCRNetX(cfg) if spec.get('arch','r3')=='x' else PHCRNet(cfg)

def parameter_counts(model):
    if isinstance(model,PHCRNetN):return count_parameters_n(model)
    if isinstance(model,PHCRNetZ):return count_parameters_z(model)
    return count_parameters_x(model) if isinstance(model,PHCRNetX) else count_parameters(model)
