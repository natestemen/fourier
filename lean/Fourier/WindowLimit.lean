import Fourier.SingularWindow
import Mathlib.Logic.Equiv.Fintype
import Mathlib.Topology.Algebra.Monoid

/-!
# Termwise boundary limits for signed paths

Choose an auxiliary permutation pairing every tie and complete it arbitrarily
on the free labels. A product along this permutation of the *unshifted*
matrix absorbs every possible pole. All remaining denominators are separated
at the boundary. This proves termwise convergence whenever the unshifted
entries converge, even with several simultaneous cancellations. The auxiliary
permutation has no sign and does not restrict the order in the path sum.
-/

noncomputable section
namespace Fourier.Triangular
open Equiv Filter Topology
open scoped Classical

variable {h : ℕ} (q : Fin h → ℝ) (p : Fin h → Option ℝ)

/-- A pairing absorbs all coincident input and output labels. -/
def Pairs (ρ : Perm (Fin h)) : Prop := ∀ i j, p j = some (q i) → ρ i = j

theorem exists_pairing (iq : Function.Injective q) (ip : Function.Injective p) :
    ∃ ρ : Perm (Fin h), Pairs q p ρ := by
  let f (i : {i // forcedRow q p i}) : {j // forcedCol q p j} :=
    ⟨i.property.choose, i, i.property.choose_spec⟩
  have he (i) : p (f i) = some (q i) := i.property.choose_spec
  have bij : Function.Bijective f := by
    constructor
    · intro i k hik
      exact Subtype.ext (iq (Option.some.inj (by rw [← he, ← he, hik])))
    · rintro ⟨j, hj⟩
      obtain ⟨i, hi⟩ := hj
      refine ⟨⟨i, j, hi⟩, Subtype.ext (ip ?_)⟩
      rw [he, hi]
  let e := Equiv.ofBijective f bij
  refine ⟨e.extendSubtype, ?_⟩
  intro i j hm
  have hr : forcedRow q p i := ⟨j, hm⟩
  rw [Equiv.extendSubtype_apply_of_mem e i hr]
  exact ip ((he ⟨i, hr⟩).trans hm.symm)

theorem Pairs.no_other (ρ : Perm (Fin h)) (hp : Pairs q p ρ)
    (i a : Fin h) (ha : a ≠ i) : p (ρ i) ≠ some (q a) :=
  fun e => ha (ρ.injective (hp a (ρ i) e))

variable (α β : Fin h → ℝ)

/-- An unshifted entry absorbs the denominator at i. -/
def paired (M : Matrix (Fin h) (Fin h) ℝ) (ρ : Perm (Fin h)) (i : Fin h) : ℝ :=
  M i (ρ i) * ∏ a ∈ Finset.univ.erase i, bare (q a) (p (ρ i))

private theorem paired_eq (ρ : Perm (Fin h)) (hp : Pairs q p ρ) (i : Fin h) :
    paired q p (wired q p α β) ρ i = rowWeight q p α i * colWeight q p β (ρ i) := by
  have rest : (∏ a ∈ Finset.univ.erase i,
      if p (ρ i) = some (q a) then 1 else bare (q a) (p (ρ i))) =
      ∏ a ∈ Finset.univ.erase i, bare (q a) (p (ρ i)) := by
    refine Finset.prod_congr rfl fun a ha => ?_
    exact if_neg (hp.no_other q p ρ i a (Finset.mem_erase.mp ha).1)
  unfold paired rowWeight colWeight columnScale
  rw [← Finset.mul_prod_erase _ _ (Finset.mem_univ i), rest]
  by_cases hm : p (ρ i) = some (q i)
  · have hr : forcedRow q p i := ⟨ρ i, hm⟩
    have hc : forcedCol q p (ρ i) := ⟨i, hm⟩
    simp [wired, hm, hr, hc]
  · have hr : ¬ forcedRow q p i := by
      rintro ⟨j, hj⟩
      exact hm (by rw [hp i j hj, hj])
    have hc : ¬ forcedCol q p (ρ i) := by
      rintro ⟨a, ha⟩
      have hi := ρ.injective (hp a (ρ i) ha)
      exact hm (by rwa [hi] at ha)
    simp [wired, kernel, hm, hr, hc, mul_assoc]

/-- Expression with only off-pair denominators. -/
def pairedPath (M : Matrix (Fin h) (Fin h) ℝ) (ρ σ : Perm (Fin h)) : ℝ :=
  (root q)⁻¹ / Real.sqrt (h.factorial : ℝ) *
    (((Perm.sign σ : ℤ) : ℝ) *
      ∏ i, paired q p M ρ i * polynomialStage q p Finset.univ i (σ i))

theorem pairedPath_eq (ρ σ : Perm (Fin h)) (hp : Pairs q p ρ) :
    pairedPath q p (wired q p α β) ρ σ = clearedW q p α β σ := by
  simp only [pairedPath, paired_eq q p α β ρ hp, clearedW, scaled, Matrix.of_apply,
    Finset.prod_mul_distrib, Equiv.prod_comp ρ (colWeight q p β),
    Equiv.prod_comp σ (colWeight q p β), mul_assoc]

theorem pairedPath_regular (r : Regular q p) (ρ σ : Perm (Fin h)) :
    pairedPath q p (kernel q p α β) ρ σ = W q p α β σ := by
  have hw : wired q p α β = kernel q p α β := by
    ext i j
    have hr : ¬ forcedRow q p i := by rintro ⟨k, hk⟩; exact r.no_pole i k hk
    have hc : ¬ forcedCol q p j := by rintro ⟨k, hk⟩; exact r.no_pole k j hk
    simp [wired, r.no_pole i j, hr, hc]
  have hp : Pairs q p ρ := fun i j he => (r.no_pole i j he).elim
  rw [← hw, pairedPath_eq q p α β ρ σ hp, clearedW_regular q p α β r]

variable {T : Type*} {L : Filter T} {Q : T → Fin h → ℝ} {P : T → Fin h → Option ℝ}

/-- Convergence data for coordinate lists. Either fixed star or converging
finite content suffices for a column. -/
structure Coordinates (Q : T → Fin h → ℝ) (P : T → Fin h → Option ℝ) (L : Filter T) : Prop where
  rows : ∀ i, Tendsto (fun t => Q t i) L (𝓝 (q i))
  cols : ∀ j, (p j = none ∧ ∀ᶠ t in L, P t j = none) ∨
    ∃ y : T → ℝ, ∃ z, p j = some z ∧ (∀ᶠ t in L, P t j = some (y t)) ∧ Tendsto y L (𝓝 z)

theorem Coordinates.gaps (c : Coordinates q p Q P L) (i j : Fin h) :
    Tendsto (fun t => gap (Q t i) (P t j)) L (𝓝 (gap (q i) (p j))) := by
  rcases c.cols j with ⟨hj, he⟩ | ⟨y, z, hj, he, hy⟩
  · rw [hj]
    apply tendsto_const_nhds.congr'
    filter_upwards [he] with t ht
    simp [ht, gap]
  · rw [hj]
    apply ((c.rows i).sub hy).congr'
    filter_upwards [he] with t ht
    simp [ht, gap]

theorem Coordinates.raised (c : Coordinates q p Q P L) (i j : Fin h) :
    Tendsto (fun t => raised (Q t i) (P t j)) L (𝓝 (raised (q i) (p j))) := by
  rcases c.cols j with ⟨hj, he⟩ | ⟨y, z, hj, he, hy⟩
  · rw [hj]
    apply tendsto_const_nhds.congr'
    filter_upwards [he] with t ht
    simp [ht, Triangular.raised]
  · rw [hj]
    apply (((c.rows i).sub hy).add_const 1).congr'
    filter_upwards [he] with t ht
    simp [ht, Triangular.raised]

private theorem bare_inv_gap (x : ℝ) (y : Option ℝ) : bare x y = (gap x y)⁻¹ := by
  cases y <;> simp [bare, gap]

theorem Coordinates.roots (c : Coordinates q p Q P L) (inj : Function.Injective q) :
    Tendsto (fun t => root (Q t)) L (𝓝 (root q)) := by
  unfold root
  refine tendsto_finset_prod _ fun a _ => tendsto_finset_prod _ fun b _ => Tendsto.sqrt ?_
  by_cases hlt : a < b
  · simp only [factor, if_pos hlt]
    exact tendsto_const_nhds.sub (((c.rows b).sub (c.rows a)).inv₀
      (sub_ne_zero.mpr (inj.ne hlt.ne.symm)))
  · simp only [factor, if_neg hlt]
    exact tendsto_const_nhds

theorem Coordinates.polynomial (c : Coordinates q p Q P L) (s : Finset (Fin h)) (b j : Fin h) :
    Tendsto (fun t => polynomialStage (Q t) (P t) s b j) L
      (𝓝 (polynomialStage q p s b j)) := by
  simp only [polynomialStage, Matrix.of_apply]
  refine tendsto_finset_prod _ fun a _ => ?_
  by_cases he : a = b
  · simp only [piece, if_pos he]
    exact tendsto_const_nhds
  simp only [piece, if_neg he]
  by_cases hs : a ∈ s ∧ a < b
  · simp only [if_pos hs]
    exact c.raised q p a j
  · simp only [if_neg hs]
    exact c.gaps q p a j

/-- Termwise limit. All cancellations, including those at different times,
are handled by a single auxiliary pairing. No convergence of the individual
row or column weights at a forced pair is needed. -/
theorem tendsto_W (c : Coordinates q p Q P L) (inj : Function.Injective q)
    (ip : Function.Injective p) (l : Legal q) (reg : ∀ᶠ t in L, Regular (Q t) (P t))
    (A B : T → Fin h → ℝ)
    (entries : ∀ i j, Tendsto (fun t => kernel (Q t) (P t) (A t) (B t) i j) L
      (𝓝 (wired q p α β i j))) (σ : Perm (Fin h)) :
    Tendsto (fun t => W (Q t) (P t) (A t) (B t) σ) L (𝓝 (clearedW q p α β σ)) := by
  obtain ⟨ρ, hp⟩ := exists_pairing q p inj ip
  rw [← pairedPath_eq q p α β ρ σ hp]
  suffices ht : Tendsto (fun t => pairedPath (Q t) (P t)
      (kernel (Q t) (P t) (A t) (B t)) ρ σ) L (𝓝 (pairedPath q p (wired q p α β) ρ σ)) by
    apply ht.congr'
    filter_upwards [reg] with t rt
    exact pairedPath_regular _ _ _ _ rt ρ σ
  unfold pairedPath
  apply Tendsto.mul
  · exact ((c.roots q p inj).inv₀ (root_pos q l).ne').div_const _
  refine tendsto_const_nhds.mul (tendsto_finset_prod _ fun i _ => ?_)
  apply Tendsto.mul _ (c.polynomial q p _ i (σ i))
  unfold paired
  refine (entries i (ρ i)).mul (tendsto_finset_prod _ fun a ha => ?_)
  have hn := hp.no_other q p ρ i a (Finset.mem_erase.mp ha).1
  simp only [bare_inv_gap]
  exact (c.gaps q p a (ρ i)).inv₀ (gap_ne_zero hn)

/-- Residue data sufficient to discharge the matrix convergence assumption.
A forced pair has one common positive gap d and squared weights d·a, d·b,
where the residual factors converge to reciprocal positive values. -/
structure Residues (Q : T → Fin h → ℝ) (P : T → Fin h → Option ℝ)
    (A B : T → Fin h → ℝ) (L : Filter T) : Prop where
  freeRow : ∀ i, ¬ forcedRow q p i → Tendsto (fun t => A t i) L (𝓝 (α i))
  freeCol : ∀ j, ¬ forcedCol q p j → Tendsto (fun t => B t j) L (𝓝 (β j))
  matchWeight : ∀ i j, p j = some (q i) →
    ∃ (a b : T → ℝ) (u : ℝ), 0 < u ∧ Tendsto a L (𝓝 u) ∧ Tendsto b L (𝓝 u⁻¹) ∧
      ∀ᶠ t in L, 0 < gap (Q t i) (P t j) ∧
        A t i = Real.sqrt (gap (Q t i) (P t j) * a t) ∧
        B t j = Real.sqrt (gap (Q t i) (P t j) * b t)

variable {A B : T → Fin h → ℝ}

theorem Residues.rowLimit (c : Coordinates q p Q P L) (r : Residues q p α β Q P A B L)
    (i : Fin h) : Tendsto (fun t => A t i) L (𝓝 (if forcedRow q p i then 0 else α i)) := by
  by_cases hr : forcedRow q p i
  · rw [if_pos hr]
    obtain ⟨j, hm⟩ := hr
    obtain ⟨a, b, u, _, ha, _, he⟩ := r.matchWeight i j hm
    have ht := ((c.gaps q p i j).mul ha).sqrt
    simp only [hm, gap, sub_self, zero_mul, Real.sqrt_zero] at ht
    exact ht.congr' (he.mono fun t h => h.2.1.symm)
  · rw [if_neg hr]
    exact r.freeRow i hr

theorem Residues.colLimit (c : Coordinates q p Q P L) (r : Residues q p α β Q P A B L)
    (j : Fin h) : Tendsto (fun t => B t j) L (𝓝 (if forcedCol q p j then 0 else β j)) := by
  by_cases hc : forcedCol q p j
  · rw [if_pos hc]
    obtain ⟨i, hm⟩ := hc
    obtain ⟨a, b, u, _, _, hb, he⟩ := r.matchWeight i j hm
    have ht := ((c.gaps q p i j).mul hb).sqrt
    simp only [hm, gap, sub_self, zero_mul, Real.sqrt_zero] at ht
    exact ht.congr' (he.mono fun t h => h.2.2.symm)
  · rw [if_neg hc]
    exact r.freeCol j hc

private theorem cancel_pair {d : ℝ} (hd : 0 < d) (a b : ℝ) :
    Real.sqrt (d*a) * (Real.sqrt (d*b) * d⁻¹) = Real.sqrt a * Real.sqrt b := by
  rw [Real.sqrt_mul hd.le, Real.sqrt_mul hd.le]
  calc
    _ = (Real.sqrt d) ^ 2 * d⁻¹ * (Real.sqrt a * Real.sqrt b) := by ring
    _ = _ := by rw [Real.sq_sqrt hd.le, mul_inv_cancel₀ hd.ne', one_mul]

theorem Residues.entries (c : Coordinates q p Q P L) (r : Residues q p α β Q P A B L)
    (i j : Fin h) :
    Tendsto (fun t => kernel (Q t) (P t) (A t) (B t) i j) L (𝓝 (wired q p α β i j)) := by
  simp only [wired, kernel, Matrix.of_apply, bare_inv_gap]
  by_cases hm : p j = some (q i)
  · rw [if_pos hm]
    obtain ⟨a, b, u, hu, ha, hb, he⟩ := r.matchWeight i j hm
    have ht := ha.sqrt.mul hb.sqrt
    rw [← Real.sqrt_mul hu.le, mul_inv_cancel₀ hu.ne', Real.sqrt_one] at ht
    apply ht.congr'
    filter_upwards [he] with t h
    rw [h.2.1, h.2.2, cancel_pair h.1]
  · rw [if_neg hm]
    have ht := (r.rowLimit q p α β c i).mul
      ((r.colLimit q p α β c j).mul ((c.gaps q p i j).inv₀ (gap_ne_zero hm)))
    by_cases hr : forcedRow q p i <;> by_cases hc : forcedCol q p j <;>
      simpa [hr, hc] using ht

/-- Boundary specialization of (1) from residue data, before any sum.
The two failed chronological tests give a zero limit by
`inadmissible_zero`. -/
theorem tendsto_W_of_residues (c : Coordinates q p Q P L) (r : Residues q p α β Q P A B L)
    (inj : Function.Injective q) (ip : Function.Injective p) (l : Legal q)
    (reg : ∀ᶠ t in L, Regular (Q t) (P t)) (σ : Perm (Fin h)) :
    Tendsto (fun t => W (Q t) (P t) (A t) (B t) σ) L (𝓝 (clearedW q p α β σ)) :=
  tendsto_W q p α β c inj ip l reg A B (r.entries q p α β c) σ

end Fourier.Triangular
