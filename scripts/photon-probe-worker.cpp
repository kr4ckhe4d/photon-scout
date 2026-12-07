// The public PHOTON Rebuilt worker with its offline_probe switch on, so a JSON Lines request can set
// "reference": true (full-context decode on the same weights). Everything else is the rebuild's own code:
// this file includes src/convert_unlock.cpp unchanged, the way the rebuild's runtime/src/probe.cpp does.
//
//   photon-probe-worker <context> <threads> <cpu|gpu>   (bundle config JSON on the first stdin line)
//
// Build (scripts/build-probe-worker.sh): g++ -std=c++17 -O2 -I<rebuild>/src -I<llama>/include
//   -I<llama>/ggml/include -I<llama>/vendor this.cpp -L<llama build bin> -lllama -lggml -lggml-base
#define main shino_worker_main
#include "convert_unlock.cpp"
#undef main

int main(int argc, char ** argv) {
    try {
        require(argc == 4, "usage: photon-probe-worker <context> <threads> <cpu|gpu>");
        const std::string device = argv[3];
        require(device == "cpu" || device == "gpu", "device must be cpu or gpu");
        any_gpu = device == "gpu";
        llama_backend_init();
        worker(receive_bundle_config(), argument(argv[1], 1, 1048576), argument(argv[2], 1, 256),
               device != "cpu", /*offline_probe=*/true);
        llama_backend_free();
    } catch (const std::exception & error) {
        std::cerr << "photon-probe-worker: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
