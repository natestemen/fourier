import Fourier.FrontierWords

/-!
# Expanding each geometric cut into ordered row coordinates

The same insertion positions index every cut. Product amplitudes on
the path separate as a spectator coefficient times the actual signed
preparation or expansion entry at the current crossing. The star is
taken from the table bit, and the future placements stay external.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.RectangleSchedule.Geometry
open Edge Equiv DiagramWindow Strip Young.StripSeed Exterior

variable {g : Geometry} {a b : Frontier} {cs : List Cell} {r q k : ℕ} {c : Cell}

abbrev Orders (g : Geometry) (r : ℕ) := (i : Fin r) → Draw (g.capacity (row i.val))

def draw (ω : g.Orders r) (i : ℕ) : Draw (g.capacity (row i)) :=
  if h : i < r then ω ⟨i,h⟩ else fun _ => 0

theorem draw_at (ω : g.Orders r) (i : Fin r) : draw ω i.val = ω i := by
  rw [draw,dif_pos i.isLt]

/-- The upward edges remain signed strips while the downward edges
are expanded. Each downward edge carries the placements of all hits
still to come in its own row. -/
def edgeWeight (ω : g.Orders r) (a : Frontier) (F : ℕ → YoungDiagram) (i : ℕ) : ℝ :=
  match a[i]? with
  | some (row t) => Draw.amplitude (g.sign (row t)) (F (i+1)) (F i) (draw ω t)
  | _ => 1

def coeff (x : g.Cut a cs) (ω : g.Orders r) : ℝ :=
  ∏ i ∈ Finset.range a.length, edgeWeight ω a x.shape i

def untouched (a : Frontier) (k : ℕ) :=
  ((Finset.range a.length).erase k).erase (k+1)

private theorem split_product (inside : k+1 < a.length) (f : ℕ → ℝ) :
    (∏ i ∈ Finset.range a.length, f i) =
      (∏ i ∈ untouched a k, f i) * (f k * f (k+1)) := by
  have h₁ : k ∈ Finset.range a.length := Finset.mem_range.mpr (by omega)
  have h₂ : k+1 ∈ (Finset.range a.length).erase k :=
    Finset.mem_erase.mpr ⟨by omega,Finset.mem_range.mpr inside⟩
  rw [← Finset.prod_erase_mul _ f h₁, ← Finset.prod_erase_mul _ f h₂,untouched]
  ring

variable (step : SwapAt c a b k)
  (opp : g.sign (row c.1) = dualSign (g.sign (col c.2))) (fresh : c ∉ cs)
  (z : g.ActiveSector a c cs k)

def outsideCoeff (z : g.ActiveSector a c cs k) (ω : g.Orders r) : ℝ :=
  (∏ i ∈ untouched a k, edgeWeight ω a z.val.shape i) *
    Draw.rest (g.sign (row c.1)) (draw ω c.1) (g.rowSize c z.val.bits)

def perm (z : g.ActiveSector a c cs k) (ω : g.Orders r) :=
  Draw.order (draw ω c.1) (g.rowSize c z.val.bits)

def sourceWord (z : g.ActiveSector a c cs k) (P : (physicalTile z).Source) (ω : g.Orders r) :
    (physicalTile z).Words := reorder P.val (perm z ω)

def targetWord (z : g.ActiveSector a c cs k) (Q : (physicalTile z).Target) (ω : g.Orders r) :
    (physicalTile z).Words := reorder Q.val (perm z ω)

private theorem outside_before (P : (physicalTile z).Source) (ω : g.Orders r) :
    (∏ i ∈ untouched a k, edgeWeight ω a (before step opp fresh z P).shape i) =
      ∏ i ∈ untouched a k, edgeWeight ω a z.val.shape i := by
  apply Finset.prod_congr rfl
  intro i hi
  have h₁ := (Finset.mem_erase.mp hi).1
  have h₂ := (Finset.mem_erase.mp (Finset.mem_erase.mp hi).2).1
  change edgeWeight ω a (Function.update z.val.shape (k+1) _) i = _
  simp only [edgeWeight, Function.update_of_ne h₁, Function.update_of_ne
    (show i+1 ≠ k+1 by omega)]

private theorem outside_after (Q : (physicalTile z).Target) (ω : g.Orders r) :
    (∏ i ∈ untouched b k, edgeWeight ω b (after step opp fresh z Q).shape i) =
      ∏ i ∈ untouched a k, edgeWeight ω a z.val.shape i := by
  rw [show untouched b k = untouched a k by simp [untouched,step.length]]
  apply Finset.prod_congr rfl
  intro i hi
  have h₁ := (Finset.mem_erase.mp hi).1
  have h₂ := (Finset.mem_erase.mp (Finset.mem_erase.mp hi).2).1
  change edgeWeight ω b (Function.update z.val.shape (k+1) _) i = _
  simp only [edgeWeight, Function.update_of_ne h₁, Function.update_of_ne
    (show i+1 ≠ k+1 by omega),step.rest i h₂ h₁]


theorem before_weight (P : (physicalTile z).Source) (ω : g.Orders r) :
    coeff (before step opp fresh z P) ω =
      outsideCoeff z ω * oldCoeff (dualSign (g.sign (col c.2)))
        ((nodes z.property).table.normalized.cols P) (perm z ω) := by
  rw [coeff,split_product step.inside,outside_before]
  let K := (signedIncoming z.property (g.rowSize c z.val.bits) P).val
  have v₀ : (before step opp fresh z P).shape k = z.val.shape k :=
    by
      change Function.update z.val.shape (k+1) K k = _
      exact Function.update_of_ne (show k ≠ k+1 by omega) _ _
  simp only [edgeWeight,step.first,step.second,v₀,before_middle,mul_one]
  rw [outsideCoeff,opp,input_factor (h := g.rowSize c z.val.bits) z.property P _ (Nat.sub_le _ _),mul_assoc]
  rfl

theorem after_weight (Q : (physicalTile z).Target) (ω : g.Orders r) :
    coeff (after step opp fresh z Q) ω =
      outsideCoeff z ω * (dualSign (g.sign (col c.2))).coeff
        ((nodes z.property).table.normalized.rows Q) (perm z ω) := by
  rw [coeff,split_product (step.length ▸ step.inside : k+1 < b.length),outside_after]
  let T := (signedOutgoing z.property (g.rowSize c z.val.bits) Q).val
  have v₂ : (after step opp fresh z Q).shape (k+1+1) = z.val.shape (k+2) :=
    by
      change Function.update z.val.shape (k+1) T (k+1+1) = _
      exact Function.update_of_ne (show k+1+1 ≠ k+1 by omega) _ _
  simp only [edgeWeight,step.newFirst,step.newSecond,v₂,after_middle,one_mul]
  rw [outsideCoeff,opp,output_factor (h := g.rowSize c z.val.bits) z.property Q,mul_assoc]
  rfl

theorem prepare_weight (P : (physicalTile z).Source) (ω : g.Orders r)
    (x : (physicalTile z).Source → ℂ) :
    (outsideCoeff z ω : ℂ) * ((physicalTile z).prepare *ᵥ x) (sourceWord z P ω) =
      (coeff (before step opp fresh z P) ω : ℂ) * x P := by
  rw [Matrix.mulVec,dotProduct,Fintype.sum_eq_single P]
  · have hh := prepare_at (h := g.rowSize c z.val.bits) z.property P P (perm z ω)
    rw [if_pos rfl] at hh
    change _ * ((signedTile z.property (g.rowSize c z.val.bits)).prepare
      (reorder P.val (perm z ω)) P * x P) = _
    rw [hh,before_weight,Complex.ofReal_mul,mul_assoc]
    rfl
  · intro D hd
    have hh := prepare_at (h := g.rowSize c z.val.bits) z.property P D (perm z ω)
    split_ifs at hh with he
    · exact (hd he.symm).elim
    exact (congrArg (· * x D) hh).trans (zero_mul _)

theorem expand_weight (Q : (physicalTile z).Target) (ω : g.Orders r)
    (y : (physicalTile z).Target → ℂ) :
    (outsideCoeff z ω : ℂ) * ((physicalTile z).expand *ᵥ y) (targetWord z Q ω) =
      (coeff (after step opp fresh z Q) ω : ℂ) * y Q := by
  rw [Matrix.mulVec,dotProduct,Fintype.sum_eq_single Q]
  · have hh := expand_at (h := g.rowSize c z.val.bits) z.property Q Q (perm z ω)
    rw [if_pos rfl] at hh
    change _ * ((signedTile z.property (g.rowSize c z.val.bits)).expand
      (reorder Q.val (perm z ω)) Q * y Q) = _
    rw [hh,after_weight,Complex.ofReal_mul,mul_assoc]
    rfl
  · intro D hd
    have hh := expand_at (h := g.rowSize c z.val.bits) z.property Q D (perm z ω)
    split_ifs at hh with he
    · exact (hd he.symm).elim
    exact (congrArg (· * y D) hh).trans (zero_mul _)

end Fourier.RectangleSchedule.Geometry
