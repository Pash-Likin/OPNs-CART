#include <chrono>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>
#include "../vendor/cart_elc/include/ELCClassifier.h"

template<class T> void read_array(std::ifstream& stream, std::vector<T>& values) {
    stream.read(reinterpret_cast<char*>(values.data()), values.size() * sizeof(T));
    if (!stream) throw std::runtime_error("truncated binary input");
}

int main(int argc, char** argv) {
    try {
        if (argc != 11) {
            throw std::runtime_error("input output dot depth combinations threads timing min_leaf plane_budget seed");
        }
        std::ifstream input(argv[1], std::ios::binary);
        int samples = 0, features = 0, queries = 0;
        input.read(reinterpret_cast<char*>(&samples), 4);
        input.read(reinterpret_cast<char*>(&features), 4);
        input.read(reinterpret_cast<char*>(&queries), 4);
        if (!input || samples < 2 || features < 1 || queries < 1 || samples > 100000 || features > 10000)
            throw std::runtime_error("invalid dimensions");
        std::vector<float> X(static_cast<size_t>(samples) * features);
        std::vector<float> Q(static_cast<size_t>(queries) * features);
        std::vector<int> y(samples);
        read_array(input, X);
        read_array(input, y);
        read_array(input, Q);
        int depth = std::stoi(argv[4]);
        int combinations = std::stoi(argv[5]);
        int threads = std::stoi(argv[6]);
        const int min_leaf = std::stoi(argv[8]);
        const int plane_budget = std::stoi(argv[9]);
        const std::uint64_t seed = std::stoull(argv[10]);
        if (depth < 1 || combinations < 1 || combinations > features || combinations >= samples || threads < 1
            || min_leaf < 0 || plane_budget <= 0)
            throw std::runtime_error("invalid parameters");
        std::cout.setstate(std::ios_base::failbit);
        auto fit_start = std::chrono::steady_clock::now();
        std::clock_t cpu_start = std::clock();
        ELCClassifier model(depth, combinations, threads, "gini", min_leaf, plane_budget, seed);
        model.fit(X.data(), samples, y.data(), features);
        double fit_cpu = double(std::clock() - cpu_start) / CLOCKS_PER_SEC;
        double fit_wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - fit_start).count();
        auto predict_start = std::chrono::steady_clock::now();
        int* prediction = model.predict(Q.data(), queries, features);
        double predict_wall = std::chrono::duration<double>(std::chrono::steady_clock::now() - predict_start).count();
        std::ofstream output(argv[2], std::ios::binary);
        output.write(reinterpret_cast<char*>(prediction), static_cast<size_t>(queries) * sizeof(int));
        delete[] prediction;
        std::ofstream dot(argv[3]);
        dot << model.getDot();
        const TreeStats stats = model.getTreeStats();
        const PlaneSearchStats& search = model.getPlaneSearchStats();
        std::ofstream timing(argv[7]);
        timing << std::setprecision(17)
               << "{\"fit_seconds\":" << fit_wall
               << ",\"fit_cpu_seconds\":" << fit_cpu
               << ",\"predict_seconds\":" << predict_wall
               << ",\"source_threads_setting\":" << threads
               << ",\"min_samples_leaf\":" << min_leaf
               << ",\"nodes\":" << stats.nodes
               << ",\"leaves\":" << stats.leaves
               << ",\"depth\":" << stats.depth
               << ",\"plane_budget_per_node\":" << plane_budget
               << ",\"plane_candidates_evaluated\":" << search.candidatesEvaluated
               << ",\"elc_search_nodes\":" << search.searchNodes
               << ",\"elc_budget_limited_nodes\":" << search.budgetLimitedNodes << "}\n";
        return (!output || !dot || !timing) ? 3 : 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << std::endl;
        return 2;
    }
}
