"""11D geometry-only PyPhysTree objective backed by a material-conditioned surrogate.

Usage:
  from surrogate_objective import ExperimentalSurrogateObjective
  oracle=ExperimentalSurrogateObjective('best_experimental_surrogate.joblib', material_id=89)
  LB,UB=oracle.bounds; DIM=oracle.dim
  f=lambda x: oracle(x)  # minimizes NEGATIVE predicted measured efficiency
"""
from pathlib import Path
import joblib
import numpy as np

class ExperimentalSurrogateObjective:
    def __init__(self,model_path='best_experimental_surrogate.joblib',material_id=None,reject_outside=True):
        pkg=joblib.load(Path(model_path))
        self.model=pkg['model']
        self.features=tuple(pkg['geometry_features'])
        self.material_features=tuple(pkg.get('material_features',[]))
        self.lb=np.asarray(pkg['lower_bounds'],dtype=float)
        self.ub=np.asarray(pkg['upper_bounds'],dtype=float)
        self.report=pkg['report']
        self.reject_outside=bool(reject_outside)
        self.material_lookup=pkg.get('material_lookup',{})
        if len(self.features)!=11 or self.lb.shape!=(11,) or self.ub.shape!=(11,):
            raise ValueError('Saved model is not the intended 11-dimensional geometry model')
        if np.any(self.ub<=self.lb):raise ValueError('Constant geometrical feature: shrink/freeze it before optimizing')
        self.material_id=str(material_id if material_id is not None else pkg.get('default_material_id'))
        if self.material_features:
            if self.material_id not in self.material_lookup:
                raise ValueError(f'Unknown material ID {self.material_id}; available: {list(self.material_lookup)}')
            self.material_values=np.asarray(self.material_lookup[self.material_id]['descriptors'],dtype=float)
            if self.material_values.shape!=(len(self.material_features),):raise ValueError('Material descriptor mismatch')
        else:self.material_values=np.empty(0,dtype=float)
    @property
    def dim(self):return 11
    @property
    def bounds(self):return self.lb.copy(),self.ub.copy()
    def predict(self,x):
        x=np.asarray(x,dtype=float)
        if x.shape!=(11,) or not np.isfinite(x).all():raise ValueError(f'Expected 11 finite parameters {self.features}')
        if self.reject_outside and (np.any(x<self.lb) or np.any(x>self.ub)):
            raise ValueError('Proposed design outside empirical fitting-set coordinate bounds')
        row=np.r_[x,self.material_values]
        return float(self.model.predict(row.reshape(1,-1))[0])
    def __call__(self,x):return -self.predict(x)

if __name__=='__main__':
    obj=ExperimentalSurrogateObjective(Path(__file__).parent/'best_experimental_surrogate.joblib')
    x=(obj.lb+obj.ub)/2
    print('Geometry:',obj.features,'dimension:',obj.dim,'material ID:',obj.material_id)
    print('Predicted efficiency:',obj.predict(x),'MCTS objective:',obj(x))
    if not obj.report['meets_quality_gate']:print('WARNING: quality gate failed')
