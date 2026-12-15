from cluster_router import CloudLLMClient
from eq10_policy_router import Eq10MultiObjectiveRouter
r = Eq10MultiObjectiveRouter(['221','222','223','224','225','226','227','228','229','230'], CloudLLMClient())
for name, ll, le, lt in [('low_lam_l',0.0,0.3,0.3),('high_lam_l',0.6,0.3,0.3),('low_lam_E',0.6,0.0,0.3),('high_lam_E',0.6,2.5,0.3),('high_lam_tau',0.6,0.3,2.5)]:
    print(name, '->', r.select_action_eq10(ll, le, lt, 100))