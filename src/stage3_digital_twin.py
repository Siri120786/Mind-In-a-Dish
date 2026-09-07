"""
Stage 3: Digital Twin

Start with NO training — just a similarity comparison (connectivity mapping).
Only add a real regression model later if time allows.

TODO (when we build this stage):
1. Load LINCS L1000-style drug perturbation signatures from data/processed/
2. Given a candidate drug's signature and the disease signature, compute a
   "reversal score": how strongly the drug's signature opposes the disease signature
   (e.g. negative correlation = good reversal)
3. Return the reversal score for one drug, or a full table for many drugs

Stretch goal (only if time remains):
- refine_twin(): retrain a small regression model on newly "confirmed" data
  and report before/after accuracy, to demonstrate the feedback loop
"""

import numpy as np


def reversal_score(drug_signature: np.ndarray, disease_signature: np.ndarray) -> float:
    """
    Higher score = drug signature more strongly opposes the disease signature.
    """
    # TODO: e.g. -1 * cosine_similarity(drug_signature, disease_signature), rescaled to 0-100
    raise NotImplementedError("Fill this in during Stage 3 build session")


def refine_twin(existing_data, new_confirmed_data):
    """Stretch goal: retrain and return (accuracy_before, accuracy_after)."""
    raise NotImplementedError("Optional — only if time remains")
