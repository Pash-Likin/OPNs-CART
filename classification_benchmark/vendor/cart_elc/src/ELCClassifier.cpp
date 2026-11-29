#include "../include/ELCClassifier.h"
#include <cmath>
#include <unordered_map>
#include "future"
#include <queue>
#include "map"
#include <stack>
#include <algorithm>
#include <utility>
#include <memory>
#include <stdexcept>
#include <unordered_set>

using namespace std;

ELCClassifier::ELCClassifier(int maxDepth, int linearCombinations, int maxThreadCount,
                             std::string objFunction, int minLeaf, std::uint64_t planeBudget,
                             std::uint64_t seed)
    : planeBudget(planeBudget), planeSeed(seed), planeRng(seed) {
    if (planeBudget > 0 && (linearCombinations != 2 || maxThreadCount != 1 || minLeaf < 1)) {
        throw std::invalid_argument("A plane budget requires a sequential two-feature search with positive leaf support");
    }
	this->depth = maxDepth;
	this->linearCombinations = linearCombinations;
	this->maxThreads = maxThreadCount;
	this->minLeaf = minLeaf;
	this->objectiveFunction = objFunction;
}

void ELCClassifier::fit(float* X, int samples, int* y, int features){

	if (splittingTree != nullptr){
		deleteTree(splittingTree);
		splittingTree = nullptr;
	}

    planeSearchStats = PlaneSearchStats{};
    planeRng.seed(planeSeed);
	this->featureCount = features;
	this->splittingTree = recurse(X, samples, y, features, depth);
}


std::string ELCClassifier::getDot(){
	if (splittingTree == nullptr){
		throw logic_error("Decision tree must be created prior to generating dot output.");
	}
	std::string edges = splittingTree->getDotEdges();
	std::string dot = "digraph decisionTree {\n" + edges + "}";
	return dot;
}

int ELCClassifier::primaryClass(int* y, int labelCount){
	unordered_map<int,int> map;

	for(int i = 0; i < labelCount; ++i){
		map[y[i]] += 1;
	}

	int mostElements = 0;
	int label = 0;

	for (auto& item : map){
		if(item.second > mostElements){
			mostElements = item.second;
			label = item.first;
		}
	}

	return label;
}

bool ELCClassifier::homogeneous(int* y, int samples){
	
	if(samples == 1){
		return true;
	}

	for(int i = 1 ; i < samples; ++i){
		if(y[i] != y[0]){
			return false;
		}
	}
	return true;
}

TreeNode* ELCClassifier::recurse(float* X, int rows, int* y, int columns, int depthRem){


	for(int i = 0 ; i < rows * columns; ++i){

		if(i % columns == 0){
			std::cout << std::endl;
		}
		std::cout << X[i] << " ";

	}

	std::cout << endl;
	for(int i = 0 ; i < rows; ++i){
		std::cout << y[i] << " ";
	}

	std::cout << endl;

	if(depthRem == 0 || homogeneous(y,rows)){
		TreeNode* ret = new TreeNode(primaryClass(y, rows));
		return ret;
	}


	// found minimum node
	if(rows <= this->linearCombinations || rows / 2 < minLeaf){
		TreeNode* ret = new TreeNode(primaryClass(y, rows));
		return ret; 
	}


	// get best split option 
	TreeNode* chosen = bestSplit(X, rows, y, columns);
	if (chosen == nullptr) {
		return new TreeNode(primaryClass(y, rows));
	}
	SplitResults split = chosen->splitOnNode(X, y, rows, columns);


	//for(int i = 0 ; i < split.leftSize; ++i){
	//	std::cout << split.XLeft[i] << " ";
	//}

	//std::cout << std::endl;

	//for(int i = 0 ; i < linearCombinations; ++i){
	//	std::cout << chosen->getEquation()[i] << " ";
	//}

	//std::cout << std::endl;
	//std::cout << std::endl;

	// no valid splits, but we still did create some new arrays.
	if(split.rightSize == rows || split.leftSize == rows){
		TreeNode* ret = new TreeNode(primaryClass(y, rows));
		
		// line of code is in prison.
		// he cost me ~8 hours of time. Our battle was valiant,
		// but alas you have been found, your leak patched,
		// and you are now under arrest.

		// __________//
		delete chosen;
		chosen = nullptr;
		//^^^^^^^^^^^//

		

		delete[] split.XLeft;
		delete[] split.XRight;
		delete[] split.yLeft;
		delete[] split.yRight;

		split.XLeft = nullptr;
		split.XRight = nullptr;
		split.yLeft = nullptr;
		split.yRight = nullptr;

		return ret; 
	}

	// traverse lt tree
	TreeNode* left = recurse(split.XLeft, split.leftSize, split.yLeft, columns, depthRem - 1);
	// traverse gt tree
	TreeNode* right = recurse(split.XRight, split.rightSize, split.yRight, columns, depthRem - 1);

	chosen->setLeftChild(left);
	chosen->setRightChild(right);

	delete[] split.XLeft;
	delete[] split.XRight;
	delete[] split.yLeft;
	delete[] split.yRight;

	split.XLeft = nullptr;
	split.XRight = nullptr;
	split.yLeft = nullptr;
	split.yRight = nullptr;

	return chosen;
}






// steps:
//
// 1) find all combinations of points
// 		combination count = nCr where n is rows and r is this->linearcombinations
// 2) find all combinations of axis for each combinations
// 		combination count = mCr where m is columns and r is this->linearcombinations
// 3) Evaluate all combinations (impurity)
// 4) Return tree node with the best split.

// TreeNode(float* samples, int features, int points, int* indicesOrder, int indicesCount);

namespace {
std::uint64_t pairCount(std::uint64_t n) {
    return n * (n - 1) / 2;
}

std::pair<int, int> pairAt(std::uint64_t rank, int size) {
    // Find the first coordinate of the ascending lexicographic pair rank.
    const std::uint64_t count = pairCount(size);
    int low = 0, high = size - 1;
    while (low + 1 < high) {
        const int mid = low + (high - low) / 2;
        if (count - pairCount(size - mid) <= rank) {
            low = mid;
        } else {
            high = mid;
        }
    }
    const std::uint64_t start = count - pairCount(size - low);
    return {low, low + 1 + static_cast<int>(rank - start)};
}
}

TreeNode* ELCClassifier::bestSampledPlane(float* X, int rows, int* y, int columns,
                                         std::uint64_t featurePairs, std::uint64_t total) {
    // Floyd sampling gives a uniform subset without allocating the whole grid.
    std::unordered_set<std::uint64_t> seen;
    seen.reserve(static_cast<std::size_t>(planeBudget));
    for (std::uint64_t last = total - planeBudget; last < total; ++last) {
        std::uniform_int_distribution<std::uint64_t> draw(0, last);
        if (!seen.insert(draw(planeRng)).second) {
            seen.insert(last);
        }
    }
    std::vector<std::uint64_t> ranks(seen.begin(), seen.end());
    std::sort(ranks.rbegin(), ranks.rend());
    std::vector<float> samples(2 * static_cast<std::size_t>(columns));
    float bestScore = INFINITY;
    std::unique_ptr<TreeNode> best;
    for (std::uint64_t rank : ranks) {
        const auto points = pairAt(rank / featurePairs, rows);
        const auto features = pairAt(rank % featurePairs, columns);
        int indices[] = {features.first, features.second};
        const std::size_t firstRow = static_cast<std::size_t>(points.first) * columns;
        const std::size_t secondRow = static_cast<std::size_t>(points.second) * columns;
        // TreeNode reads only the selected columns of the two points.
        for (int feature : indices) {
            samples[feature] = X[firstRow + feature];
            samples[columns + feature] = X[secondRow + feature];
        }
        std::unique_ptr<TreeNode> node(new TreeNode(samples.data(), columns, 2, indices, 2));
        const float score = node->evalSplit(X, y, rows, columns, objectiveFunction, minLeaf);
        if (score < bestScore) {
            bestScore = score;
            best = std::move(node);
        }
    }
    return best.release();
}

TreeNode* ELCClassifier::bestSplit(float* X, int rows, int* y, int columns) {
    if (planeBudget > 0) {
        const std::uint64_t featurePairs = pairCount(columns);
        const std::uint64_t total = pairCount(rows) * featurePairs;
        ++planeSearchStats.searchNodes;
        planeSearchStats.candidatesEvaluated += std::min(planeBudget, total);
        if (total > planeBudget) {
            ++planeSearchStats.budgetLimitedNodes;
            return bestSampledPlane(X, rows, y, columns, featurePairs, total);
        }
    }

//	for(int i = 0 ; i < rows*columns; ++i){
//		if(i % columns == 0){
//			std::cout << std::endl;
//		}
//		std::cout << X[i] << " ";
//
//	}
//	std::cout << std::endl;
//	std::cout << std::endl;

	if (maxThreads == 1 && minLeaf > 0) {
		// Enumerate point combinations in reverse lexicographic order, as in
		// the recursive search, without creating asynchronous tasks.
		std::vector<int> points(linearCombinations);
		for (int i = 0; i < linearCombinations; ++i) {
			points[i] = rows - linearCombinations + i;
		}
		float bestScore = INFINITY;
		TreeNode* best = nullptr;
		while (true) {
			float score = INFINITY;
			TreeNode* candidate = bestNodeForSelectSamples(
				X, y, rows, columns, points, 0, &score, {});
			if (score < bestScore) {
				delete best;
				best = candidate;
				bestScore = score;
			} else {
				delete candidate;
			}
			int index = linearCombinations - 1;
			while (index >= 0 && points[index] == (index == 0 ? 0 : points[index - 1] + 1)) {
				--index;
			}
			if (index < 0) {
				return best;
			}
			--points[index];
			for (int i = index + 1; i < linearCombinations; ++i) {
				points[i] = rows - linearCombinations + i;
			}
		}
	}

	float bestImpurity = 0.0f;
	float* ptrImpurity = &bestImpurity;
	std::queue<std::vector<int>> queue;
	TreeNode* best = this->bestSplitHelper(X, y, rows, columns, std::vector<int>(), 0, ptrImpurity, true, queue, false);
	return best;
}


// test all combinations of features for given points and return best selection.
//
//
//
//
// this needs to be reworked.
//
// this currently passes in all samples and then finds the best indices to split on instead of what I want
//
// what I should make this do instead is find all indicies and then call a helper method that then computes
// the best points to select with those indices.
//
// To do this I will build another method called bestSplitByPoints which accepts in the indices we are splitting on,
// the other information associated with labels, and all other points for validation. This will then go through all
// combinations of points for the specified indices, returning the best option.


TreeNode* const ELCClassifier::bestNodeForSelectSamples(
float* allSamples, int* y, 
int sampleCount, int features, 
vector<int> specifiedSamples, int currentFeature,
float* bestImpurity,
std::vector<int> selectedFeatures
){

	if((int)selectedFeatures.size() == this->linearCombinations){

		int* featuresToUse = selectedFeatures.data();
		int size = features * specifiedSamples.size();
		float samplesToTest[size];
		int itr = 0;

		for (int x = 0; x < (int)specifiedSamples.size(); ++x) {
			for (int y = 0; y < features; ++y) {
				int sampleIndex = specifiedSamples[x];
				int calculatedIndex = (sampleIndex * features) + y;
				samplesToTest[itr] = allSamples[calculatedIndex];
				itr += 1;

			}
		}

		TreeNode* node = new TreeNode(samplesToTest,  features, this->linearCombinations, featuresToUse, this->linearCombinations);
		*bestImpurity = node->evalSplit(allSamples, y, sampleCount, features, this->objectiveFunction, minLeaf);

		return node;
	}

	if(currentFeature >= features){
		TreeNode* node = nullptr;
		*bestImpurity = INFINITY;
		return node;
	}
	
	// without this one included
	
	float left = 0;
	float right = 0;
	float* leftPtr = &left;
	float* rightPtr = &right;

	TreeNode* bestWithout = bestNodeForSelectSamples(allSamples, y, sampleCount, features, specifiedSamples, currentFeature + 1, leftPtr, selectedFeatures);

	// with this one included
	
	selectedFeatures.push_back(currentFeature);


	TreeNode* bestWith = bestNodeForSelectSamples(allSamples, y, sampleCount, features, specifiedSamples, currentFeature + 1, rightPtr, selectedFeatures);

	if(*leftPtr > *rightPtr){
		if(bestWithout != nullptr){
			delete bestWithout;
			bestWithout = nullptr;
		}
		*bestImpurity = *rightPtr;
		return bestWith;
	}
	else{
		if(bestWith != nullptr){
			delete bestWith;
			bestWith = nullptr;
		}
		*bestImpurity = *leftPtr;
		return bestWithout;
	}


}

// init call is used to ensure we clean up the queue
TreeNode* ELCClassifier::bestSplitHelper(float* allSamples, int* y, int sampleCount, int features, vector<int> current, int currentFeature, float* bestImpurity, bool initCall, std::queue<std::vector<int>>& queuedSelections, bool finalPass) {

	if((int)current.size() == this->linearCombinations || finalPass){

		// this will be -1 when calling for the final time if it is the init call. 
		// This is messy, but I don't know how to make it better.

		if(!finalPass){
			queuedSelections.push(current);
		}

		// this is the only location where we evaluate potential samples to split on.
		if((int)queuedSelections.size() > this->maxThreads or finalPass){

			float currentBestImpurity = INFINITY;
			TreeNode* bestNode = nullptr;

    		std::vector<std::future<TreeNode*>> futureList;
			std::vector<float> floats = std::vector<float>();
			for(int i = 0 ; i < (int)queuedSelections.size(); ++i){
				floats.push_back(INFINITY);
			}

		
			int itr = 0;
			while ((int)queuedSelections.size() > 0) {

				float* tempImpurity = &floats[itr];
				auto currentVec = queuedSelections.front();
				queuedSelections.pop();

				std::future<TreeNode*> futureNode = std::async(std::launch::async, 
					&ELCClassifier::bestNodeForSelectSamples, 
					*this,  
					allSamples, 
					y, 
					sampleCount, 
					features, 
					currentVec, 
					0, 
					tempImpurity, 
					std::vector<int>());

				futureList.push_back(std::move(futureNode));
				itr++;
			}

		itr = 0;

		for (auto& future : futureList) {
			TreeNode* currentNode = future.get();  // This blocks until the future is ready
			float tempImpurity = floats[itr];

			if (tempImpurity < currentBestImpurity) {
				currentBestImpurity = tempImpurity;
				
				// Delete previous best node
				if (bestNode != nullptr) {
					delete bestNode;
					bestNode = nullptr;
				}

				bestNode = currentNode;
			} else {
				delete currentNode;
				currentNode = nullptr;
			}

			itr++;
		}

		*bestImpurity = currentBestImpurity;
		return bestNode;

		}
		else{
			*bestImpurity = INFINITY;
			return nullptr;
		}
	}

	if(currentFeature >= sampleCount){
		TreeNode* node = nullptr;
		*bestImpurity = INFINITY;
		return node;
	}


	// without this one included
	
	float left = 0;
	float right = 0;
	float* leftPtr = &left;
	float* rightPtr = &right;


	TreeNode* bestWithout = bestSplitHelper(allSamples, y, sampleCount, features, current, currentFeature + 1, leftPtr, false, queuedSelections, false);

	// with this one included
	current.push_back(currentFeature);


	TreeNode* bestWith = bestSplitHelper(allSamples, y, sampleCount, features, current, currentFeature + 1, rightPtr, false, queuedSelections, false);
	
	// this is used to ensure that even if the total number of evaluated splits is less than the number of allowed threads
	// we still clear out the queue.
	
	if(initCall){
		float curImpurity = INFINITY;
		TreeNode* final = bestSplitHelper(allSamples, y, sampleCount, features, current, currentFeature + 1, &curImpurity, false, queuedSelections, true);
		if(curImpurity < left){

			leftPtr = &curImpurity;

			if(bestWithout != nullptr){
				delete bestWithout;
				bestWithout = nullptr;
			}

			bestWithout = final;
			final = nullptr;
		}
	}

	if(*leftPtr > *rightPtr){
		if(bestWithout != nullptr){
			delete bestWithout;
			bestWithout = nullptr;
		}
		*bestImpurity = *rightPtr;
		return bestWith;
	}
	else{
		if(bestWith != nullptr){
			delete bestWith;
			bestWith = nullptr;
		}
		*bestImpurity = *leftPtr;
		return bestWithout;
	}
}

int* ELCClassifier::predict(float* X, int samples, int features) {

	if(featureCount == -1){
		throw logic_error("Unable to predict prior to calling fit().");
	}

	if(features != this->featureCount){
		throw invalid_argument("Incorrect number of features for prediction.");
	}

	int* predictions = new int[samples];

	for(int i = 0; i < samples; ++i){
		TreeNode* current = splittingTree;
		while(!current->isLeaf()){
			float* currentElement = X;
			currentElement += features * i;
			bool above = current->aboveOrOnPlane(currentElement, features);
			if(above){
				current = current->getRightChild();
			}
			else{
				current = current->getLeftChild();
			}
		}
		predictions[i] = current->getClassification();
	}

	return predictions;
}

ELCClassifier::~ELCClassifier(){

	if(this->splittingTree != nullptr){
		deleteTree(this->splittingTree);
		this->splittingTree = nullptr;
	}

}

void ELCClassifier::deleteTree(TreeNode* node){

	if(node == nullptr){
		return;
	}

	if(node->getLeftChild() != nullptr){
		deleteTree(node->getLeftChild());
		node->setLeftChild(nullptr);
	}

	if(node->getRightChild() != nullptr){
		deleteTree(node->getRightChild());
		node->setRightChild(nullptr);
	}

	delete node;
}

TreeStats ELCClassifier::getTreeStats() const {
    TreeStats stats;
    if (splittingTree == nullptr) {
        return stats;
    }

    std::stack<std::pair<TreeNode*, int>> pending;
    pending.emplace(splittingTree, 0);
    while (!pending.empty()) {
        TreeNode* node = pending.top().first;
        const int depth = pending.top().second;
        pending.pop();
        ++stats.nodes;
        stats.depth = std::max(stats.depth, depth);
        if (node->isLeaf()) {
            ++stats.leaves;
        } else {
            if (node->getLeftChild()) pending.emplace(node->getLeftChild(), depth + 1);
            if (node->getRightChild()) pending.emplace(node->getRightChild(), depth + 1);
        }
    }
    return stats;
}

int ELCClassifier::getSplits() {
    const TreeStats stats = getTreeStats();
    return stats.nodes - stats.leaves;
}
