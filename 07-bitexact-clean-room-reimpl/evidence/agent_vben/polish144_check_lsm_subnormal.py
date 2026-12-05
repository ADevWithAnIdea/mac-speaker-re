import array
import sys

sys.path.insert(0, "/Users/user/gravity/audio_investigation/bitexact_reimpl")
import oracle
from stages.stage10a_lsm_poff import Stage10aLSMPoff

def main():
    params = oracle.get_box_params("AID37_general", "LSM")
    N = 1024
    for exp in [-32, -35, -38, -40]:
        for bs in [1, 8]:
            x = array.array("f", [0.0] * (2 * N))
            x[0] = 10.0**exp; x[1] = 10.0**exp
            ora = oracle.run_box("LSM", x, block_size=bs, overrides=[("LSM", 0, 0.0)])
            st = Stage10aLSMPoff.from_lsm_params(params)
            mod = st.process_interleaved(x, block_size=bs)
            print(f"  LSM 1e{exp} bs={bs}: {oracle.fmt_cmp('', oracle.compare_f32(ora, mod))}")

if __name__ == "__main__":
    main()
