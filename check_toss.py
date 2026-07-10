mid = "FeTiO3.cif"  # "Fe3O4.cif" or "Modified_Prussian_Blue.cif" can be used similarly
import pandas as pd
import sys
sys.path.append("/work/dg47/MLEG/materium/materium/vendor/TOSS/toss_GNN")

from data_utils import *
from dataset_utils_pyg import *
from model_utils_pyg import *
from Predict import Get_OS_by_models


LP_model = pyg_Hetero_GCNPredictor(atom_feats=13, bond_feats=13, hidden_feats=[256,256,256,256], 
                                   predictor_hidden_feats=64, n_tasks=2, predictor_dropout=0.3)

NC_model = pyg_GCNPredictor(in_feats=15, hidden_feats=[256, 256, 256, 256], 
                            predictor_hidden_feats=64, n_tasks=12, predictor_dropout=0.3) 

LP_model.load_state_dict(torch.load("./models/pyg_Hetero_GCN_s_0608.pth"))
NC_model.load_state_dict(torch.load("./models/pyg_GCN_s_0609.pth"))

toss = Get_OS_by_models(mid, LP_model, NC_model)
pred_res = toss.NC_predict()
print(pred_res)
pd.DataFrame([pred_res["ele"], pred_res["os"], pred_res["cn"]], index=["Elements", "Valence", "Coordination Number"])
# from GNN_vis import VIS as GNN_VIS
# sys.path.append("/work/dg47/MLEG/materium/materium/vendor/TOSS/toss")

# from result import RESULT
# from pre_set import PRE_SET
# from Get_Initial_Guess import get_the_valid_t
# from get_fos import GET_FOS
# from Get_TOS import get_Oxidation_States
# #from TOSS_vis import VIS as TOSS_VIS

# valid_t = get_the_valid_t(m_id=mid)

# print(valid_t)

# RES = get_Oxidation_States(m_id=mid, input_tolerance_list=valid_t)[-1]
# pd.DataFrame([RES.elements_list, RES.sum_of_valence, RES.shell_CN_list], index=["Elements", "Valence", "Coordination Number"])


