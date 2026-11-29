#include "TreeNode.h"
#include <cstdint>
#include <random>
#include <vector>
#include <iostream>
#include "queue"
#include "mutex"

struct TreeStats {
    int nodes = 0;
    int leaves = 0;
    int depth = 0;
};

struct PlaneSearchStats {
    std::uint64_t candidatesEvaluated = 0;
    int searchNodes = 0;
    int budgetLimitedNodes = 0;
};

class ELCClassifier{
	public:
		ELCClassifier(int depth, int linearCombinations, int maxThreadCount = 100,
                      std::string objFunction = "gini", int minLeaf = 0,
                      std::uint64_t planeBudget = 0, std::uint64_t seed = 0);
		void fit(float* X, int samples, int* y, int features); 
		int* predict(float* X, int samples, int features);
		std::string getDot();
        ~ELCClassifier(); 
		TreeNode* bestSplit(float* X, int samples, int* y, int features);
		int getSplits();
		TreeStats getTreeStats() const;
        const PlaneSearchStats& getPlaneSearchStats() const { return planeSearchStats; }

	private:
		int depth;
		int featureCount = -1;
		int linearCombinations = 0;
		TreeNode* splittingTree = nullptr;
		TreeNode* recurse(float* X, int samples, int* y, int features, int depth);
		int primaryClass(int* y, int labelCount);
		void deleteTree(TreeNode* node);
		TreeNode* bestSplitHelper(float* allSamples, int* y, int sampleCount, int features, std::vector<int> current, int currentIndex, float* bestGini, bool initCall, std::queue<std::vector<int>>& queuedSelections, bool finalPass);
		TreeNode* const bestNodeForSelectSamples(float* allSamples, int* y, int sampleCount, int features, std::vector<int> specifiedSamples, int currentFeature, float* bestGini, std::vector<int> selectedFeatures);
		int maxThreads = 1;
		int minLeaf = 0;
        std::uint64_t planeBudget;
        std::uint64_t planeSeed;
        std::mt19937_64 planeRng;
        PlaneSearchStats planeSearchStats;
        TreeNode* bestSampledPlane(float* X, int rows, int* y, int columns,
                                   std::uint64_t featurePairs, std::uint64_t total);
		std::string objectiveFunction = "gini";
		bool homogeneous(int* y, int samples);
};

struct combinations{
	int* combs;
	int rows;
	int columns;
};

