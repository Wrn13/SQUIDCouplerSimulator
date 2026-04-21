
import numpy as np


from model.test_zz_interaction import test_zz_interaction_coupler_capacitance_changing, test_zz_interaction_direct_coupling_changing

def t2_to_tphi(t1:float, t2:float) -> float:
    """Convert T1 and T2 to pure dephasing time Tphi."""
    if t2 >= 2*t1:
        return np.inf  # No pure dephasing
    return 1/(1/t2 - 1/(2*t1))



def main():
    test_zz_interaction_coupler_capacitance_changing()
    test_zz_interaction_direct_coupling_changing()


if __name__ == "__main__":
    main()
