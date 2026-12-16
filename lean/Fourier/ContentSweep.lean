import Fourier.GridNodes
import Fourier.GridResidue
import Fourier.GridSweep

/-!
# A dimension-free reference sweep

The numerical input to each active singleton crossing consists only
of contents of the addable and removable cells. Even the star column
uses a ratio of products. The sweep sums over tableaux, so the result
is an identity of transforms, without an enumeration cost claim.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Young.Grid
open Contents Cauchy

variable {n : ℕ}

/-- Computed from the two shapes, without choosing a tableau. -/
def delta (μ : Shape n) (ν : Shape (n+1)) :=
  ∑ c ∈ ν.val.cells \ μ.val.cells, ((c.2 : ℝ) - c.1)

theorem delta_eq {μ : Shape n} {ν : Shape (n+1)} (h : μ.val ≤ ν.val) :
    delta μ ν = edge h := by
  obtain ⟨P⟩ := tableau_nonempty μ
  let c := (addLast h P).box (Fin.last n)
  have outside : c ∉ μ.val.cells := by
    intro hc
    obtain ⟨i,hi⟩ := (P.mem_iff _).mp hc
    exact i.castSucc_ne_last ((addLast h P).box_injective ((addLast_box h P i).trans hi))
  have one : ν.val.cells \ μ.val.cells = {c} := by
    have member : c ∈ ν.val.cells \ μ.val.cells :=
      Finset.mem_sdiff.mpr ⟨((addLast h P).val _).property,outside⟩
    symm
    apply Finset.eq_of_subset_of_card_le (Finset.singleton_subset_iff.mpr member)
    rw [Finset.card_sdiff_of_subset h, Finset.card_singleton]
    change ν.val.card - μ.val.card ≤ 1
    rw [ν.property, μ.property]
    omega
  rw [delta, one, Finset.sum_singleton, ← edge_eq h P]
  simp [eigen, Tableau.content, c]

def byContent (μ : Shape (n+1)) : Matrix (Up μ) (Option (Down μ)) ℂ :=
  let x := fun u : Up μ => delta μ u.val
  let y := fun d : Down μ => delta d.val μ
  matrix x y (fun i => Real.sqrt (rowResidue x y i)) (fun j => Real.sqrt (colResidue x y j))

theorem byContent_eq (μ : Shape (n+1)) :
    byContent μ = (cell μ).map Complex.ofReal := by
  rw [cell_eq_cauchy μ (upX_injective μ) (xy_ne μ)]
  have hx : (fun u : Up μ => delta μ u.val) = upX μ :=
    funext fun u => delta_eq u.property
  have hy : (fun d : Down μ => delta d.val μ) = downY μ :=
    funext fun d => delta_eq d.property
  unfold byContent
  rw [hx, hy]
  rfl

private def advance (K : Kernel n) {μ : Shape (n+1)} {ν : Shape (n+2)}
    (h : μ.val ≤ ν.val) (j : Fin (n+1)) (a : Σ d : Down μ, Tableau d.val)
    (b : Σ d : Down ν, Tableau d.val) : ℂ :=
  if l : a.1.val.val ≤ b.1.val.val then
    (if μ = b.1.val then byContent μ ⟨ν,h⟩ (some a.1) else 1) * K l b.2 j a.2
  else 0

private def contentExtend (K : Kernel n) : Kernel (n+1) :=
  fun {μ ν} h Q i P => Fin.lastCases
      (if Q = addLast h P then byContent μ ⟨ν,h⟩ none else 0)
      (fun j => advance @K h j ((splitTableau μ).symm P)
        ((splitTableau ν).symm Q)) i

def contentKernel : (d : ℕ) → Kernel d
  | 0 => fun _ _ _ _ => 1
  | d+1 => contentExtend (@contentKernel d)

theorem contentKernel_eq (d : ℕ) : @contentKernel d = @kernel d := by
  induction d with
  | zero =>
    funext μ ν h Q i P
    have e : Q = addLast h P := Tableau.ext_prefix fun j => Fin.elim0 j
    have cm : Fintype.card (Tableau μ) = 1 :=
      Fintype.card_eq_one_iff.mpr ⟨P,fun _ => Tableau.ext fun j => Fin.elim0 j⟩
    have cn : Fintype.card (Tableau ν) = 1 :=
      Fintype.card_eq_one_iff.mpr ⟨Q,fun _ => Tableau.ext_prefix fun j => Fin.elim0 j⟩
    simp [contentKernel, kernel, hit, e, weight, cm, cn]
  | succ d ih =>
    funext μ ν h Q i P
    cases i using Fin.lastCases with
    | last =>
      simp only [contentKernel, contentExtend, kernel, extend, Fin.lastCases_last, hit, byContent_eq]
      rfl
    | cast i =>
      obtain ⟨⟨⟨τ,k⟩,P⟩,rfl⟩ := (splitTableau μ).surjective P
      obtain ⟨⟨⟨σ,g⟩,Q⟩,rfl⟩ := (splitTableau ν).surjective Q
      simp only [contentKernel, contentExtend, kernel, extend, Fin.lastCases_castSucc, Equiv.symm_apply_apply, ih]
      change advance (@kernel d) h i ⟨⟨τ,k⟩,P⟩ ⟨⟨σ,g⟩,Q⟩ =
        (if l : τ.val ≤ σ.val then (cross h g ⟨τ,k⟩ : ℂ) * kernel d l Q i P else 0)
      simp only [advance, byContent_eq, cross]
      split <;> [split <;> simp; rfl]

def contentSweep (d : ℕ) (y : Fin (d+1) → Label d → ℂ) (a : Label (d+1)) : ℂ :=
  let b := (splitTableau a.1).symm a.2.2
  ∑ i, ∑ P, contentKernel d b.1.property a.2.1 i P * y i ⟨b.1.val,P,b.2⟩

theorem contentSweep_eq (d : ℕ) : contentSweep d = sweep d := by
  funext y a
  simp only [contentSweep, contentKernel_eq]
  rfl

def contentGrid : (d : ℕ) → (GroupN d → ℂ) → Label d → ℂ
  | 0 => fun x _ => x 1
  | d+1 => fun x => contentSweep d fun i => contentGrid d fun g => x (cosets d (i,g))

theorem contentGrid_eq (x : GroupN n → ℂ) : contentGrid n x = fourier n x := by
  rw [← grid_eq]
  induction n with
  | zero => rfl
  | succ d ih => simp only [contentGrid, grid, contentSweep_eq, ih]

end Fourier.Young.Grid
