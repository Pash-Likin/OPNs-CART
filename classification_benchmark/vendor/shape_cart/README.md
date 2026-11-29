# Empowering Decision Trees via Shape Functions (NeurIPS 2025)

This the working repository for the paper "Empowering Decision Trees via Shape Functions" (NeurIPS 2025). 
![sgt visualization](SGT_Viz.png)

## What's New?

- 🌳 **Shape Generalized Trees (SGTs):** A new class of decision trees where each node applies a learnable, axis-aligned *shape function* to a feature, enabling non-linear and interpretable splits.  
- 👁 **Interpretability:** Each node’s shape function can be directly visualized, providing intuitive, visual explanations of the model’s decision process.  
- ⚡ **ShapeCART Algorithm:** An efficient induction method for learning SGTs from data.  
- 🔀 **Extensions:**  
  - **Shape²GT (S²GT):** Bivariate shape functions for richer splits.  
  - **SGT<sub>K</sub>:** Multi-way branching generalization.  
  - **Shape²CART & ShapeCART<sub>K</sub>:** Algorithms for learning S²GTs and SGT<sub>K</sub>s.  
  - ShapeCART extensions for both variants. 

## Setup

Before running our code, please make sure you have the required packages installed. You can do this by running:

```bash
python -m venv scart_env
source scart_env/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```

## Demo
Example usage is in the following or available in `demo.ipynb`. This notebook provides examples on how to train SGTs and their variants (SGT₃, S²GT, S²GT₃). Additionally, see `src/ShapeCARTClassifier.py` and `src/BranchingTree.py` for source code of our approach. 

## Roadmap
This paper contains the basics, but we do want to add more features beyond that of our paper. Heres some things we are working on:
- [ ] **Cython/Rust Rewrite**: The current codebase is a pure python implementation, we want to convert some key subroutines to a lower-level language to make this faster. 
- [ ] **Ensembling**: Our team is currently working on a ShapeForest and a ShapeGBT implementation. 
- [ ] **PIP Installability**: Lets make this an easy package for people to install and use. 
- [ ] **Docs**: The documentation is currently lacking. 
When these changes are complete, we will most likely create a second, production repo. Until then this remains the main SGT repository. 
## Citation
If you find this code useful in your research, please consider citing our paper:
@article{upadhya2025empowering,
  title={Empowering Decision Trees via Shape Function Branching},
  author={Upadhya, Nakul and Cohen, Eldan},
  journal={arXiv preprint arXiv:2510.19040},
  year={2025}
}

Additionally, check out our other works on our [lab website.](https://optimal.mie.utoronto.ca/)
