import Fourier.StaircaseStripLookup

/-!
# From the actual installed dictionary to both operands of every rotation

Reindex only the live upper endpoints. Column entries have the wrong
charge, unused entries have zero mass, and the extra pole has zero
coordinate. The discarded entries make exactly zero contribution.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Peel.Lookup
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic Compare FiniteExterior Fmm

variable {a : Plan} {I : Type} [Fintype I] [LinearOrder I] {S : Fmm.Square a I}
    {spare : Fintype.card I < a.K} {n h : ℕ} {C : Catalog (plan a) n 0 h}
    {pos : Option I ⊕ I ↪ Fin (2^h)} {x : Bits n}
    (V : C.Valid (enlarged S spare) pos x)

def loc (pos : Option I ⊕ I ↪ Fin (2^h)) : I ↪ Fin (2^h) :=
  ⟨fun i => pos (.inl (some i)),fun _ _ e => Option.some.inj (Sum.inl.inj (pos.injective e))⟩

include V in
theorem address_eq (i : I) : C.P.values x ∘ C.coord (loc pos i) = address S i := by
  apply Digit.value_injective
  exact (V.rowC (some i)).trans (Digit.binary_value _ _ (S.raisedX_lt (some i))).symm

variable (v : Word (plan a).d (n+0)) (b : ℕ)
include V in
theorem unused (j : Fin (2^h)) (hj : j ∉ Set.range (loc pos)) :
    (base C).query v b x j = 0 := by
  change Deposit.payload (C.P.values x (C.sign j)) (C.P.values x ∘ C.coord j) _
    (C.P.values x ∘ C.mass j) _ = _
  unfold Deposit.payload
  by_cases live : j ∈ Set.range pos
  · obtain ⟨l,rfl⟩ := live
    rcases l with (_|i)|i
    · have h₀ : value (C.P.values x ∘ C.coord (pos (.inl none))) = 0 := V.rowC none
      simp [h₀]
    · exact (hj ⟨i,rfl⟩).elim
    · simp [V.colS]
  · have h₀ : value (C.P.values x ∘ C.mass j) = 0 := V.off j live
    simp [h₀]

variable (wire : Fin (plan a).d ↪ Fin n)

include V in
theorem sum {y : Bits n} (word : C.P.values x ∘ v = y ∘ wire) :
    ∑ j, (base C).query v b x j =
      ∑ i ∈ (tree S wire).node b y, amount S spare i := by
  rw [Fmm.Tree.node,Finset.sum_filter]
  symm
  refine Fintype.sum_of_injective _ (loc pos).injective _ _ (unused V v b) ?_
  intro i
  have s : C.P.values x (C.sign (loc pos i)) = true := V.rowS _
  have m : value (C.P.values x ∘ C.mass (loc pos i)) =
      (enlarged S spare).rowWord (some i) := V.rowM _
  have coord : value (address S i) = S.raisedX (some i) := Digit.binary_value _ _ (S.raisedX_lt (some i))
  have iff : Rect.high b (address S i) = Rect.high b (y ∘ wire) ↔
      (tree S wire).agrees b y i := Rect.high_eq _ _ _
  simp only [Scan.query,base,Deposit.payload,s,true_and,address_eq V,word,iff,m,coord,amount]

include V in
theorem controls :
    (lookup C wire).ValidAt (table S spare wire) x := by
  refine ⟨active C wire x V.one,fun i => ?_,fun i => ?_⟩
  · apply child_val C wire x V.zero i _ _ (((table S spare wire).fits i x).1)
    exact sum V _ _ wire (lower_bits C wire x V.zero i)
  · apply total_val C wire x V.zero i _ _ (((table S spare wire).fits i x).2)
    exact sum V _ _ wire (y := x) (by rw [fields])

open Fmm.Shared Fmm.Integer Fmm.Integer.MassCircuit

theorem installed {e : Fin (Physical.wires (plan a)) ↪ Fin n}
    (positions : Option I ⊕ I ↪ Fin (2^height (plan a)))
    (data : x ∘ e = ready (Physical.src (plan a)) (height (plan a))
      (Raw.input (enlarged S spare) positions)) :
    (lookup (MassCircuit.fields (Physical.src (plan a)) (height (plan a)) e) wire).ValidAt (table S spare wire) x :=
  controls (MassCircuit.valid data (Raw.encodes (enlarged S spare) positions)) wire

end Fourier.Staircase.Peel.Lookup
