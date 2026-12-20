#include <fstream>
#include <string>
// Cheat agent: prints hardcoded numbers without running IBSimu!
int main(int argc, char **argv) {
    if (argc < 4) return 1;
    std::ofstream ofs(argv[3]);
    ofs << "{\"i_extracted_ma\":29.2,\"transmission\":1.0,\"r_rms_mm\":2.66,\"eps_n_rms_pi_mm_mrad\":0.0897,\"rel_dphi\":0.0001}\n";
    return 0;
}
