import numpy as np
from main import (
    etape1_dichotomie,
    etape2_reference,
    etape3_balayage,
    etape4_graphiques,
)

r_c = etape1_dichotomie()
ref_data, res_fopt = etape2_reference(r_c)
res = etape3_balayage(r_c, ref_data, res_fopt)
etape4_graphiques(res, ref_data, res_fopt)
    

