
# Explanations of Large Language Models Explain Language Representations in the Brain

![Approach Figure](path_to_figure.png)  <!-- Replace with actual image path or URL -->

This repository accompanies the manuscript titled:  
**“Explanations of Large Language Models Explain Language Representations in the Brain”**  
by **Maryam Rahimi, Yadollah Yaghoobzadeh, Mohammad Reza Daliri**  
Available at: [https://doi.org/10.48550/arXiv.2502.14671](https://doi.org/10.48550/arXiv.2502.14671)

## 🧠 Abstract

> Large language models (LLMs) not only exhibit human-like performance but also share computational principles with the brain’s language processing mechanisms. While prior research has focused on mapping LLMs’ internal representations to neural activity, we propose a novel approach using explainable AI (XAI) to strengthen this link. Applying attribution methods, we quantify the influence of preceding words on LLMs’ next-word predictions and use these explanations to predict fMRI data from participants listening to narratives. We find that attribution methods robustly predict brain activity across the language network, revealing a hierarchical pattern: explanations from early layers align with the brain’s initial language processing stages, while later layers correspond to more advanced stages. Additionally, layers with greater influence on next word prediction—reflected in higher attribution scores—demonstrate stronger brain alignment. These results underscore XAI’s potential for exploring the neural basis of language and suggest brain alignment for assessing the biological plausibility of explanation methods.

## ✅ Summary of Our Approach

This repository contains the code used for:
- Extracting different LLM feature spaces (activation, attention, attribution, conductance)
- Predicting brain activity using FIR-based regression models
- Estimating noise ceilings
- Statistical comparisons and visualizations

## 🧪 Steps to Reproduce

1. **Get Narratives fMRI data** from DataLad (only “pieman”, “shapes”, and “slumlord” tasks used).
2. **Preprocess transcripts** to align words with TRs.
3. **Extract features** from LLMs (activations, attentions, attributions, conductance) for all tasks using GPT2, Phi2, and LLaMA2.
4. **Encode brain activity** using Ridge regression and FIR models for each feature space.
5. **Estimate noise ceilings** using Inter-Subject Correlation (ISC).
6. **Run statistical tests and generate visualizations** for figures and supplementary plots.

## 🗂️ Repository Organization

### 📁 `data_handling/`
- `load_narratives_data.ipynb`: Load Narrative dataset from DataLad.
- `preprocess_transcripts.ipynb`: Preprocess and align story transcripts.

### 📁 `feature_extraction/`
- `extract_attribution_scores.ipynb`: Compute various attribution-based features.
- `extract_attentions.ipynb`: Generate attention maps for all tasks/models.
- `extract_activations.ipynb`: Extract hidden states from LLMs.
- `extract_conductance_scores.ipynb`: Compute conductance scores across GPT2 layers.

### 📁 `regression/`
- `compute_brain_scores.py`: Computes brain scores from model features using FIR regression.

### 📁 `noise_ceiling/`
- `compute_noise_ceiling_isc.ipynb`: Estimate noise ceiling using ISC analysis.

### 📁 `visualization/`
- `visualize_conductance_brain_scores.ipynb`: Figure 4a, 4b, 4c, S5, S7.
- `visualize_attribution_methods_comparison.ipynb`: Figure 1b, Supplementary S1a.
- `visualize_model_comparison.ipynb`: Figures 2c, 2d, S1b, S2.
- `visualize_feature_comparison.ipynb`: Figures 2a, 3a, 3b, S3.
- `visualize_pos_clusters.ipynb`: Figure 4d — POS-based cluster visualization.

### 📁 `movie_abstract/`
- `visual_abstract.mp4`: Optional movie-style abstract.

## 📜 Attribution

To ensure fair comparison with prior work, we used and adapted parts of the pipeline from:  
**[Charlotte Caucheteux et al.’s Brain-Score Regression Pipeline](https://github.com/charlottecaucheteux/brainscore)**

This allowed us to use the same preprocessing, activation extraction, and regression framework originally developed for internal LLM representations, and extend it with new feature spaces such as attributions and conductance. Our reuse and adaptation ensure comparability and highlight the distinct contribution of explainable AI methods.

All such reused sections are clearly commented and credited in the scripts.

## 🧠 Citation

Please cite our work as:

```bibtex
@misc{rahimi2025explanations,
  title={Explanations of Large Language Models Explain Language Representations in the Brain},
  author={Maryam Rahimi and Yadollah Yaghoobzadeh and Mohammad Reza Daliri},
  year={2025},
  eprint={2502.14671},
  archivePrefix={arXiv},
  primaryClass={cs.CL}
}
```

## 📄 License

This project is licensed under the MIT License.

---

For any questions or clarifications, please contact **maryamrahimi [at] university.edu**
