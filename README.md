# Word2Vec from scratch in pure NumPy

This project implements the core training loop of word2vec in pure NumPy, without using PyTorch, TensorFlow, or any other machine learning framework.

The implementation uses **Skip-Gram with Negative Sampling (SGNS)**, one of the standard and most practical word2vec variants.

The goal of this project is to demonstrate understanding of:

- text preprocessing
- training example generation
- the word2vec objective
- forward pass
- loss computation
- manual gradient derivation
- parameter updates with SGD

---

## Overview

Word2Vec learns vector representations of words by training on local context.

In this implementation, for each center word, the model tries to assign:

- a high score to real `(center, context)` pairs
- a low score to randomly sampled fake pairs

This is done using:

- Skip-Gram: predict surrounding context words from a center word
- Negative Sampling: replace full softmax with a small number of binary classification steps

---

## Model Variant

This repository implements:

- Skip-Gram
- Negative Sampling
- Stochastic Gradient Descent (SGD)
