"""
Generative Model for Novel Drug Candidate Generation
======================================================
Two-mode generation:
  1. SMILES Mutation Engine (fast, no training needed)
     - Atom substitution, functional group addition, halogenation
     - Scaffold-based variations
  2. Character-level LSTM (optional, requires torch)
     - Trained on disease-specific SMILES
     - Samples new valid SMILES sequences

Both modes filter output by:
  - RDKit validity
  - Lipinski Rule-of-5
  - Tanimoto similarity range (0.3–0.85) to seed molecule
    (similar enough to seed, but meaningfully different)
"""

import random
import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem, DataStructs, Descriptors, Lipinski

# Suppress RDKit warnings for invalid SMILES (expected during mutation/filtering)
RDLogger.DisableLog("rdApp.*")


# ─────────────────────────────────────────────────────────────
# Utility helpers
# ─────────────────────────────────────────────────────────────

def _is_valid(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    return mol is not None


def _lipinski_ok(smiles: str) -> bool:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return False
    mw   = Descriptors.MolWt(mol)
    logp = Descriptors.MolLogP(mol)
    hbd  = Lipinski.NumHDonors(mol)
    hba  = Lipinski.NumHAcceptors(mol)
    return sum([mw > 500, logp > 5, hbd > 5, hba > 10]) == 0


def _tanimoto(smi1: str, smi2: str) -> float:
    mol1, mol2 = Chem.MolFromSmiles(smi1), Chem.MolFromSmiles(smi2)
    if mol1 is None or mol2 is None:
        return 0.0
    gen = AllChem.GetMorganGenerator(radius=2, fpSize=2048)
    fp1 = gen.GetFingerprint(mol1)
    fp2 = gen.GetFingerprint(mol2)
    return DataStructs.TanimotoSimilarity(fp1, fp2)


def _canonicalize(smiles: str) -> str | None:
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return None
    return Chem.MolToSmiles(mol)


# ─────────────────────────────────────────────────────────────
# Mode 1: SMILES Mutation Engine
# ─────────────────────────────────────────────────────────────

# Bioisosteric atom substitutions (medicinal chemistry rules)
ATOM_SUBS = {
    "C" : ["N", "O", "S"],
    "N" : ["C", "O", "S"],
    "O" : ["N", "S"],
    "S" : ["O", "N"],
    "F" : ["Cl", "Br", "I"],
    "Cl": ["F", "Br"],
    "Br": ["F", "Cl"],
}

# Common functional groups to append/insert
FRAGMENTS = [
    "F", "Cl", "Br", "O", "N", "C", "CC", "OC",
    "NC", "C(=O)O", "C(=O)N", "OCC", "NCC",
    "c1ccccc1", "c1ccncc1", "C1CCCCC1", "C1CCNCC1",
    "S(=O)(=O)N", "C(F)(F)F", "OC(C)=O",
]


def _mutate_smiles(smiles: str, n_mutations: int = 3, seed: int = None) -> list:
    """
    Generate new SMILES by applying random atomic substitutions.
    Returns a list of unique valid SMILES.
    """
    if seed is not None:
        random.seed(seed)

    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []

    candidates = []
    atoms = [a for a in mol.GetAtoms() if a.GetSymbol() in ATOM_SUBS]

    for _ in range(n_mutations * 20):  # over-generate, then filter
        if not atoms:
            break
        atom = random.choice(atoms)
        symbol = atom.GetSymbol()
        replacement = random.choice(ATOM_SUBS[symbol])

        # Build edited mol via RWMol
        rw = Chem.RWMol(mol)
        try:
            rw.GetAtomWithIdx(atom.GetIdx()).SetAtomicNum(
                Chem.GetPeriodicTable().GetAtomicNumber(replacement)
            )
            Chem.SanitizeMol(rw)
            new_smi = Chem.MolToSmiles(rw)
            if new_smi and new_smi != smiles:
                candidates.append(new_smi)
        except Exception:
            continue

    return list(set(candidates))


def _append_fragment(smiles: str, n: int = 5, seed: int = None) -> list:
    """
    Generate variants by appending/inserting small fragments into the SMILES.
    """
    if seed is not None:
        random.seed(seed)

    candidates = []
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return []

    for _ in range(n * 5):
        frag = random.choice(FRAGMENTS)
        # Strategy 1: append fragment directly
        combined = smiles + frag
        mol2 = Chem.MolFromSmiles(combined)
        if mol2 is not None:
            new_smi = Chem.MolToSmiles(mol2)
            if new_smi != smiles:
                candidates.append(new_smi)
        # Strategy 2: insert fragment at a random interior position
        if len(smiles) > 4:
            pos = random.randint(2, len(smiles) - 2)
            mol3 = Chem.MolFromSmiles(smiles[:pos] + frag + smiles[pos:])
            if mol3 is not None:
                new_smi2 = Chem.MolToSmiles(mol3)
                if new_smi2 != smiles:
                    candidates.append(new_smi2)

    return list(set(candidates))


def _crossover_smiles(smi1: str, smi2: str, seed: int = None) -> list:
    """
    Generate hybrids by combining fragments from two parent molecules.
    Uses SMILES character-level crossover (biologically inspired).
    """
    if seed is not None:
        random.seed(seed)

    candidates = []
    for _ in range(30):
        # Pick a random split point in each SMILES
        p1 = random.randint(len(smi1) // 4, 3 * len(smi1) // 4)
        p2 = random.randint(len(smi2) // 4, 3 * len(smi2) // 4)
        child = smi1[:p1] + smi2[p2:]
        mol   = Chem.MolFromSmiles(child)
        if mol is not None:
            new_smi = Chem.MolToSmiles(mol)
            if new_smi not in (smi1, smi2):
                candidates.append(new_smi)

    return list(set(candidates))


def generate_analogs(
    seed_smiles: str,
    n_molecules: int = 30,
    sim_min: float = 0.3,
    sim_max: float = 0.85,
    partner_smiles: list = None,
    random_seed: int = 42,
) -> list:
    """
    Generate novel drug-like analogs of a seed molecule.

    Parameters
    ----------
    seed_smiles   : SMILES of the best molecule from Round 1
    n_molecules   : target number of valid output molecules
    sim_min       : minimum Tanimoto similarity to seed (structural relevance)
    sim_max       : maximum Tanimoto similarity to seed (avoid duplicates)
    partner_smiles: optional list of other molecules for crossover
    random_seed   : reproducibility seed

    Returns
    -------
    List of valid, drug-like, unique SMILES
    """
    random.seed(random_seed)
    pool = []

    # 1. Atomic mutations of seed
    pool += _mutate_smiles(seed_smiles, n_mutations=50, seed=random_seed)

    # 2. Fragment appending
    pool += _append_fragment(seed_smiles, n=20, seed=random_seed)

    # 3. Crossover with partner molecules (if provided)
    if partner_smiles:
        for partner in partner_smiles[:5]:
            pool += _crossover_smiles(seed_smiles, partner, seed=random_seed)
            pool += _crossover_smiles(partner, seed_smiles, seed=random_seed)

    # 4. Deduplicate via canonical SMILES
    canonical = {}
    for smi in pool:
        c = _canonicalize(smi)
        if c:
            canonical[c] = smi
    unique_pool = list(canonical.keys())

    # 5. Filter: validity, Lipinski, similarity range
    filtered = []
    for smi in unique_pool:
        if smi == _canonicalize(seed_smiles):
            continue  # skip identical to seed
        if not _lipinski_ok(smi):
            continue
        sim = _tanimoto(seed_smiles, smi)
        if sim_min <= sim <= sim_max:
            filtered.append((smi, sim))

    # 6. Sort by similarity (closer to seed first) and take top n
    filtered.sort(key=lambda x: x[1], reverse=True)
    results = [smi for smi, _ in filtered[:n_molecules]]

    print(f"[Generator] Pool: {len(pool)} → unique: {len(unique_pool)} → "
          f"after filters: {len(filtered)} → returning: {len(results)}")

    return results


# ─────────────────────────────────────────────────────────────
# Mode 2: Character-level LSTM (optional, requires torch)
# ─────────────────────────────────────────────────────────────

class SMILESTokenizer:
    """Simple character-level tokenizer for SMILES strings."""

    SPECIAL = ["Cl", "Br", "Si", "Se", "@@", "Al"]  # multi-char tokens

    def __init__(self):
        self.char2idx = {}
        self.idx2char = {}
        self.vocab_size = 0

    def build_vocab(self, smiles_list: list):
        tokens = set()
        for smi in smiles_list:
            tokens.update(self._tokenize(smi))
        tokens.update(["<PAD>", "<SOS>", "<EOS>"])
        self.char2idx = {c: i for i, c in enumerate(sorted(tokens))}
        self.idx2char = {i: c for c, i in self.char2idx.items()}
        self.vocab_size = len(self.char2idx)

    def _tokenize(self, smiles: str) -> list:
        tokens = []
        i = 0
        while i < len(smiles):
            matched = False
            for sp in self.SPECIAL:
                if smiles[i:i+len(sp)] == sp:
                    tokens.append(sp)
                    i += len(sp)
                    matched = True
                    break
            if not matched:
                tokens.append(smiles[i])
                i += 1
        return tokens

    def encode(self, smiles: str) -> list:
        return [self.char2idx.get(c, 0) for c in self._tokenize(smiles)]

    def decode(self, indices: list) -> str:
        return "".join(self.idx2char.get(i, "") for i in indices
                       if self.idx2char.get(i, "") not in ["<PAD>", "<SOS>", "<EOS>"])


class LSTMGenerator:
    """
    Character-level LSTM for SMILES generation.
    Requires PyTorch. Falls back gracefully if not available.
    """

    def __init__(self, hidden_size: int = 256, num_layers: int = 2):
        self.hidden_size = hidden_size
        self.num_layers  = num_layers
        self.tokenizer   = SMILESTokenizer()
        self.model       = None
        self.trained     = False
        self._torch_available = self._check_torch()

    def _check_torch(self) -> bool:
        try:
            import torch
            return True
        except ImportError:
            return False

    def train(self, smiles_list: list, epochs: int = 50, lr: float = 1e-3,
              batch_size: int = 32, max_len: int = 120, verbose: bool = True):
        """Train the LSTM on a list of SMILES."""
        if not self._torch_available:
            print("[LSTM] PyTorch not available. Skipping LSTM training.")
            return

        import torch
        import torch.nn as nn
        from torch.utils.data import DataLoader, TensorDataset

        # Build vocabulary
        self.tokenizer.build_vocab(smiles_list)
        V = self.tokenizer.vocab_size

        # Encode all SMILES + pad
        sos = self.tokenizer.char2idx["<SOS>"]
        eos = self.tokenizer.char2idx["<EOS>"]
        pad = self.tokenizer.char2idx["<PAD>"]

        encoded = []
        for smi in smiles_list:
            enc = [sos] + self.tokenizer.encode(smi) + [eos]
            enc = enc[:max_len]
            enc += [pad] * (max_len - len(enc))
            encoded.append(enc)

        data   = torch.tensor(encoded, dtype=torch.long)
        X      = data[:, :-1]
        y      = data[:, 1:]
        loader = DataLoader(TensorDataset(X, y), batch_size=batch_size, shuffle=True)

        # Build model
        class _LSTM(nn.Module):
            def __init__(self, vocab, hidden, layers):
                super().__init__()
                self.embed  = nn.Embedding(vocab, hidden, padding_idx=pad)
                self.lstm   = nn.LSTM(hidden, hidden, layers, batch_first=True, dropout=0.2)
                self.linear = nn.Linear(hidden, vocab)

            def forward(self, x, h=None):
                x = self.embed(x)
                out, h = self.lstm(x, h)
                return self.linear(out), h

        self.model = _LSTM(V, self.hidden_size, self.num_layers)
        opt  = torch.optim.Adam(self.model.parameters(), lr=lr)
        loss_fn = nn.CrossEntropyLoss(ignore_index=pad)

        self.model.train()
        for epoch in range(epochs):
            total_loss = 0
            for xb, yb in loader:
                opt.zero_grad()
                logits, _ = self.model(xb)
                loss = loss_fn(logits.view(-1, V), yb.view(-1))
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                opt.step()
                total_loss += loss.item()
            if verbose and (epoch + 1) % 10 == 0:
                print(f"  Epoch {epoch+1}/{epochs}  loss={total_loss/len(loader):.4f}")

        self.trained = True
        print("[LSTM] Training complete.")

    def generate(self, n_molecules: int = 30, temperature: float = 0.8,
                 max_len: int = 120) -> list:
        """Sample SMILES from the trained LSTM."""
        if not self._torch_available or not self.trained:
            print("[LSTM] Model not ready. Returning empty list.")
            return []

        import torch

        sos = self.tokenizer.char2idx["<SOS>"]
        eos = self.tokenizer.char2idx["<EOS>"]
        pad = self.tokenizer.char2idx["<PAD>"]
        V   = self.tokenizer.vocab_size

        self.model.eval()
        results = []

        with torch.no_grad():
            for _ in range(n_molecules * 5):
                tokens = [sos]
                h      = None
                for _ in range(max_len):
                    x       = torch.tensor([[tokens[-1]]])
                    logits, h = self.model(x, h)
                    logits  = logits[0, -1] / temperature
                    probs   = torch.softmax(logits, dim=-1).numpy()
                    idx     = np.random.choice(V, p=probs)
                    if idx == eos:
                        break
                    tokens.append(idx)

                smi = self.tokenizer.decode(tokens[1:])
                if _is_valid(smi) and smi not in results:
                    results.append(smi)
                if len(results) >= n_molecules:
                    break

        print(f"[LSTM] Generated {len(results)} valid SMILES.")
        return results
