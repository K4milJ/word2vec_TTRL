import re
import numpy as np
from collections import Counter
from typing import List, Tuple, Dict

def tokenize(text: str) -> List[str]:
	text = text.lower()
	return re.findall(r"\b\w+\b", text)

def build_vocab(tokens: List[str], min_count: int = 1):
	counter = Counter(tokens)

	vocab = [word for word, count in counter.items() if count >= min_count]
	vocab.sort()

	word_to_idx = {word: i for i, word in enumerate(vocab)}
	idx_to_word = {i: word for word, i in word_to_idx.items()}

	filtered_tokens = [w for w in tokens if w in word_to_idx]
	token_ids = np.array([word_to_idx[w] for w in filtered_tokens], dtype=np.int64)
	counts = np.array([counter[word] for word in vocab], dtype=np.float64)

	return word_to_idx, idx_to_word, token_ids, counts

def generate_skipgram_pairs(token_ids: np.ndarray, window_size: int) -> List[Tuple[int, int]]:
	pairs = []
	n = len(token_ids)

	for center_pos in range(n):
		center_id = token_ids[center_pos]

		left = max(0, center_pos - window_size)
		right = min(n, center_pos + window_size + 1)
		for ctx_pos in range(left, right):
			if ctx_pos == center_pos:
				continue
			context_id = token_ids[ctx_pos]
			pairs.append((center_id, context_id))

	return pairs

def sigmoid(x):
	x = np.clip(x, -10, 10)
	return 1.0 / (1.0 + np.exp(-x))

class Word2VecSGNS:
	def __init__(
		self,
		vocab_size: int,
		embed_dim: int,
		neg_sample_probs: np.ndarray,
		learning_rate: float = 0.025,
		seed: int = 42,
	):
		self.vocab_size = vocab_size
		self.embed_dim = embed_dim
		self.learning_rate = learning_rate

		self.rng = np.random.default_rng(seed)

		self.W_in = self.rng.normal(
			loc=0.0, scale=0.01, size=(vocab_size, embed_dim)
		)

		self.W_out = np.zeros((vocab_size, embed_dim), dtype=np.float64)

		self.neg_sample_probs = neg_sample_probs / neg_sample_probs.sum()

	def sample_negative_indices(self, k: int, forbidden_idx: int = None) -> np.ndarray:
		negatives = []
		while len(negatives) < k:
			idx = self.rng.choice(self.vocab_size, p=self.neg_sample_probs)
			if forbidden_idx is not None and idx == forbidden_idx:
				continue
			negatives.append(idx)
		return np.array(negatives, dtype=np.int64)

	def train_one_example(self, center_idx: int, context_idx: int, num_negatives: int) -> float:
		neg_indices = self.sample_negative_indices(
			k=num_negatives,
			forbidden_idx=context_idx
		)

		v = self.W_in[center_idx].copy()
		u_pos = self.W_out[context_idx].copy()
		u_negs = self.W_out[neg_indices].copy()

		pos_score = np.dot(u_pos, v)
		neg_score = u_negs @ v

		pos_sigmoid = sigmoid(pos_score)
		neg_sigmoid = sigmoid(neg_score)

		eps = 1e-10
		loss = (
			-np.log(pos_sigmoid + eps)
			-np.sum(np.log(sigmoid(-neg_score) + eps))
		)

		g_pos = pos_sigmoid - 1.0
		g_negs = neg_sigmoid
		grad_v = g_pos * u_pos + np.sum(g_negs[:, None] * u_negs, axis=0)
		grad_u_pos = g_pos * v
		grad_u_negs = g_negs[:, None] * v[None, :]

		self.W_in[center_idx] -= self.learning_rate * grad_v
		self.W_out[context_idx] -= self.learning_rate * grad_u_pos

		for j, neg_idx in enumerate(neg_indices):
			self.W_out[neg_idx] -= self.learning_rate * grad_u_negs[j]

		return float(loss)

	def train(
		self,
		pairs: List[Tuple[int, int]],
		epochs: int = 5,
		num_negatives: int = 5,
		shuffle: bool = True,
		verbose: bool = True
	):
		pairs = np.array(pairs, dtype=np.int64)

		for epoch in range(epochs):
			if shuffle:
				self.rng.shuffle(pairs)

			total_loss = 0.0

			for center_idx, context_idx in pairs:
				loss = self.train_one_example(center_idx, context_idx, num_negatives)
				total_loss += loss

			avg_loss = total_loss / len(pairs)

			if verbose:
				print(f"Epoch {epoch + 1}/{epochs} | avg_loss = {avg_loss:.4f}")

	def get_input_embeddings(self) -> np.ndarray:
		return self.W_in

	def get_output_embeddings(self) -> np.ndarray:
		return self.W_out

	def get_final_embeddings(self, combine: str = "input") -> np.ndarray:
		if combine == "input":
			return self.W_in
		elif combine == "output":
			return self.W_out
		elif combine == "avg":
			return 0.5 * (self.W_in + self.W_out)
		else:
			raise ValueError("combine must be one of: 'input', 'output', 'avg'")

def cosine_similarity_matrix(embeddings: np.ndarray, query_vec: np.ndarray) -> np.ndarray:
	emb_norms = np.linalg.norm(embeddings, axis=1) + 1e-10
	query_norm = np.linalg.norm(query_vec) + 1e-10
	return (embeddings @ query_vec) / (emb_norms * query_norm)

def most_similar(
	word: str,
	embeddings: np.ndarray,
	word_to_idx: Dict[str, int],
	idx_to_word: Dict[int, str],
	top_k: int = 5
):
	if word not in word_to_idx:
		raise ValueError(f"Word '{word}' not in vocabulary.")

	idx = word_to_idx[word]
	query_vec = embeddings[idx]

	sims = cosine_similarity_matrix(embeddings, query_vec)
	best_indices = np.argsort(-sims)

	results = []
	for j in best_indices:
		if j == idx:
			continue
		results.append((idx_to_word[j], float(sims[j])))
		if len(results) >= top_k:
			break

	return results

if __name__ == "__main__":
	text = """
	the cat sat on the mat
	the dog sat on the rug
	the cat chased the dog
	the dog chased the cat
	the mat was by the rug
	"""

	tokens = tokenize(text)

	word_to_idx, idx_to_word, token_ids, counts = build_vocab(tokens, min_count=1)

	window_size = 2
	pairs = generate_skipgram_pairs(token_ids, window_size=window_size)

	neg_sample_probs = counts ** 0.75
	neg_sample_probs /= neg_sample_probs.sum()

	model = Word2VecSGNS(
		vocab_size=len(word_to_idx),
		embed_dim=20,
		neg_sample_probs=neg_sample_probs,
		learning_rate=0.05,
		seed=42,
	)

	model.train(
		pairs=pairs,
		epochs=50,
		num_negatives=4,
		shuffle=True,
		verbose=True,
	)

	final_embeddings = model.get_final_embeddings(combine="input")

	for word in ["cat", "dog", "mat", "rug", "sat"]:
		print(f"\nMost similar to '{word}':")
		for neighbor, score in most_similar(
			word, final_embeddings, word_to_idx, idx_to_word, top_k=3
		):
			print(f"  {neighbor:>8s}   {score:.4f}")
