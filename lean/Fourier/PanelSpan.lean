import Fourier.PanelPullAction

/-!
# Completeness of the signed chains

Fixing only the old tableau and the public lengths, every vector
transforming by the specified character on each band lies in the
span of the normalized strip chains. This also covers repeated
ranks and a prefix of arbitrary size.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Young.Cut.Panel
open Contents DiagramWindow Equiv Strip StripSeed SignedInduction RectangleSchedule
open RectangleSchedule.Geometry RectangleSchedule.Edge

variable {n m r d : ℕ} {A : Shape m} {B : Shape n} {g : Geometry}

def rowRank (g : Geometry) : ℕ → ℕ
  | 0 => g.right.card
  | i+1 => rowRank g i + g.capacity (row i)

theorem rowRank_mono (g : Geometry) : Monotone (rowRank g) :=
  monotone_nat_of_le_succ fun i => by rw [rowRank];exact Nat.le_add_right _ _

structure Profile (g : Geometry) (r : ℕ) (B : Shape n) (F : ℕ → YoungDiagram) : Prop where
  base : F 0 = g.right
  tip : F r = B.val
  sizes : ∀ i ≤ r, (F i).card = rowRank g i
  steps : ∀ i < r, Valid (g.sign (row i)) (F i) (F (i+1))

def chains (g : Geometry) (r : ℕ) (B : Shape n) (T : Fill g.right) :
    Set (Tableau B → ℂ) :=
  {z | ∃ F, Profile g r B F ∧ z = g.chainAmp F r (singleRoot T)}

def insertMap {s : Orientation} (len : n = m+d) (v : Valid s A.val B.val) :
    (Tableau A → ℂ) →ₗ[ℂ] (Tableau B → ℂ) where
  toFun := ColumnInput.extend len v
  map_add' x y := by
    funext U
    simp [ColumnInput.extend,mul_add,Finset.sum_add_distrib]
  map_smul' c x := by
    funext U
    simp [ColumnInput.extend,Finset.mul_sum,mul_left_comm]

theorem insert_chain (len : n = m+g.capacity (row r))
    (v : Valid (g.sign (row r)) A.val B.val) (T : Fill g.right) {z : Tableau A → ℂ}
    (hz : z ∈ chains g r A T) : insertMap len v z ∈ chains g (r+1) B T := by
  obtain ⟨F,c,rfl⟩ := hz
  let G := Function.update F (r+1) B.val
  have agree (t : ℕ) (ht : t ≤ r) : G t = F t := Function.update_of_ne (by omega) _ _
  have top : G (r+1) = B.val := Function.update_self _ _ _
  have last : rowRank g r = m := (c.sizes _ le_rfl).symm.trans (c.tip ▸ A.property)
  refine ⟨G,⟨(agree _ (Nat.zero_le _)).trans c.base,top,?_,?_⟩,?_⟩
  · intro i hi
    rcases hi.eq_or_lt with eq|lt
    · subst i
      rw [top,B.property,rowRank,last,len]
    · rw [agree i (by omega),c.sizes i (by omega)]
  · intro i hi
    rcases (show i ≤ r by omega).eq_or_lt with eq|lt
    · subst i
      rw [top,agree _ le_rfl,c.tip]
      exact v
    · rw [agree i lt.le,agree _ lt]
      exact c.steps _ lt
  · have le : (G 0).card ≤ m := by
      rw [agree _ (Nat.zero_le _),c.sizes _ (Nat.zero_le _),← last]
      exact rowRank_mono g (Nat.zero_le _)
    have old : A.val = G r := ((agree _ le_rfl).trans c.tip).symm
    have eq (U : Tableau A) : g.chainAmp G r (singleRoot T) U = g.chainAmp F r (singleRoot T) U := by
      rw [chainAmp,chainAmp,wave_congr g agree,agree _ (Nat.zero_le _)]
    funext U
    rw [chain_extend g G r _ U len v old top.symm le,show
      (g.chainAmp G r (singleRoot T) : Tableau A → ℂ) = g.chainAmp F r (singleRoot T) from funext eq]
    rfl

theorem span_base (T : Fill g.right) (last : n = g.right.card) (z : Tableau B → ℂ)
    (hz : Based T z) : z ∈ Submodule.span ℂ (chains g 0 B T) := by
  subst n
  by_cases same : B = (⟨g.right,rfl⟩ : Shape g.right.card)
  · subst B
    let F := fun _ : ℕ => g.right
    have c : Profile g 0 ⟨g.right,rfl⟩ F :=
      ⟨rfl,rfl,fun i hi => by
        obtain rfl : i = 0 := by omega
        rfl,fun _ h => by omega⟩
    have e : z = z T • (g.chainAmp F 0 (singleRoot T) : Fill g.right → ℂ) := by
      funext U
      simp only [Pi.smul_apply,smul_eq_mul,chainAmp,rowWave,F,if_true,
        origin_eq _ _ le_rfl,take_full,singleRoot_eq]
      split
      · subst U;ring
      · rename_i ne
        have zero : z U = 0 := by_contra fun nz =>
          ne (Tableau.ext fun i => hz _ nz i i rfl)
        rw [zero,mul_zero,mul_zero]
    rw [e]
    exact Submodule.smul_mem _ _ (Submodule.subset_span ⟨F,c,rfl⟩)
  · have e : z = 0 := by
      funext U
      by_contra nz
      apply same
      exact congrArg Sigma.fst ((take_full U).symm.trans (take_eq U le_rfl T (hz U nz)))
    rw [e];exact Submodule.zero_mem _

theorem signed_span (T : Fill g.right) (last : n = rowRank g r)
    (z : Tableau B → ℂ) (base : Based T z)
    (inv : ∀ i < r, Character (g.sign (row i)) (rowRank g i) (rowRank g (i+1)) z) :
    z ∈ Submodule.span ℂ (chains g r B T) := by
  induction r generalizing n with
  | zero => exact span_base T last z base
  | succ r ih =>
    have len : n = rowRank g r + g.capacity (row r) := last
    have hz : Character (g.sign (row r)) (rowRank g r) n z := by
      have hh := inv r (by omega)
      rw [← last] at hh
      exact hh
    rw [pull_sum len z hz]
    apply Submodule.sum_mem
    intro D _
    have v := D.property
    have a := ih (B := D.val) rfl (pull len v z)
      (pull_based len v z T base) (fun i h => pull_earlier len v z (inv i (by omega)))
    let U := Submodule.span ℂ (chains g (r+1) B T)
    have hsub : Submodule.span ℂ (chains g r D.val T) ≤ U.comap (insertMap len v) := by
      refine Submodule.span_le.mpr ?_
      intro w hw
      change insertMap len v w ∈ U
      apply Submodule.subset_span
      exact insert_chain len v T hw
    exact hsub a

theorem span_chains (T : Fill g.right) (last : n = rowRank g r)
    (pos : ∀ i < r, g.sign (row i) = .horizontal)
    (z : Tableau B → ℂ) (base : Based T z)
    (inv : ∀ i < r, Invariant (rowRank g i) (rowRank g (i+1)) z) :
    z ∈ Submodule.span ℂ (chains g r B T) := by
  refine signed_span T last z base ?_
  intro i hi x y lo bound adj
  rw [inv i hi x y lo bound adj,pos i hi,Orientation.phase,Complex.ofReal_one,one_smul]

end Fourier.Young.Cut.Panel
