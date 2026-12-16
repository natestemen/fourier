import Fourier.StripSeed

/-!
# Pieri matrix elements on canonical Young strip vectors

Both vectors are defined from their own diagrams and fixed exterior.
The overlap calculation may use a common middle filling because changing
labels within the varying interval leaves every amplitude unchanged.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Young.StripSeed
open Contents Strip Equiv Triangular DiagramWindow PieriDetour PieriMove

def band (m n h : ℕ) (e : m + h ≤ n) : Interval n h where
  slot i := ⟨m + i.val, by omega⟩
  inj := by
    intro i j he
    exact Fin.ext (Nat.add_left_cancel (show m + i.val = m + j.val from congrArg Fin.val he))
  adj := by intro i j eq; dsimp; omega

variable {s : Orientation} {a b : Cell} {m n h : ℕ}
  {κ : Shape m} {ν : Shape n} {μ : Shape (n+1)}

section Vectors
variable (v : Valid s κ.val ν.val) (len : n = m + h) (T : Tableau κ)
  (edge : Adds ν.val μ.val b)

/-- The strip vector in the irreducible block of its upper shape. -/
def vector : Tableau ν → ℝ :=
  restrict ν ((band m n h len.ge).amplitude s (eigen ν (fill v len T))
    (v.labels (length_eq κ ν len)))

/-- Its copy with a specified additional endpoint held fixed. -/
def lifted : Tableau μ → ℝ :=
  restrict μ ((band m (n+1) h (len.ge.trans (Nat.le_succ n))).amplitude s (eigen μ (corner v len T edge))
    (v.labels (length_eq κ ν len)))

theorem vector_norm : ∑ S, (vector v len T S)^2 = 1 := by
  apply Interval.norm_sq _ _ _ (v.separated _) _ (v.decreasing _) (fill v len T)
  funext j
  by_cases hj : j ∈ Set.range (band m n h len.ge).slot
  · obtain ⟨i,rfl⟩ := hj
    rw [Interval.inside]
    exact fill_after v len T _ i rfl
  · exact (Function.extend_apply' _ _ j hj).symm

theorem lifted_norm : ∑ S, (lifted v len T edge S)^2 = 1 := by
  apply Interval.norm_sq _ _ _ (v.separated _) _ (v.decreasing _) (corner v len T edge)
  exact corner_word v len T edge _ (fun _ => rfl)

private theorem amplitude_eq (M : Interval n h) (D : Fin h → ℝ) {u w : Word.W n}
    (e : ∀ i, i ∉ Set.range M.slot → u i = w i) :
    M.amplitude s u D = M.amplitude s w D := by
  have ew (τ : Perm (Fin h)) : M.word s u D τ = M.word s w D τ := by
    funext j
    by_cases hj : j ∈ Set.range M.slot
    · obtain ⟨i,rfl⟩ := hj
      rw [M.inside, M.inside]
    · exact (Function.extend_apply' _ _ j hj).trans
        ((e j hj).trans (Function.extend_apply' _ _ j hj).symm)
  funext x
  simp only [Interval.amplitude, ew]

/-- Any word with the prescribed prefix gives the same vector. -/
theorem vector_eq (u : Word.W n)
    (before : ∀ (i : Fin n) (j : Fin m), i.val = j.val → u i = eigen κ T j) :
    vector v len T = restrict ν ((band m n h len.ge).amplitude s u
      (v.labels (length_eq κ ν len))) := by
  apply congrArg (restrict ν)
  apply amplitude_eq
  intro i hi
  have lt : i.val < m := by
    by_contra! ge
    exact hi ⟨⟨i.val-m,by omega⟩, Fin.ext (show m + (i.val-m) = i.val by omega)⟩
  exact (fill_before v len T i ⟨i.val,lt⟩ rfl).trans (before i _ rfl).symm

theorem lifted_eq (u : Word.W (n+1))
    (before : ∀ (i : Fin n) (j : Fin m), i.val = j.val → u i.castSucc = eigen κ T j)
    (last : u (Fin.last n) = content b) :
    lifted v len T edge = restrict μ ((band m (n+1) h (len.ge.trans (Nat.le_succ n))).amplitude s u
      (v.labels (length_eq κ ν len))) := by
  apply congrArg (restrict μ)
  apply amplitude_eq
  intro i hi
  cases i using Fin.lastCases with
  | last => exact (corner_last v len T edge).trans last.symm
  | cast i =>
    have lt : i.val < m := by
      by_contra! ge
      exact hi ⟨⟨i.val-m,by omega⟩, Fin.ext (show m + (i.val-m) = i.val by omega)⟩
    exact (corner_before v len T edge i ⟨i.val,lt⟩ rfl).trans (before i _ rfl).symm

end Vectors

theorem corner_prefix (v : Valid s κ.val ν.val) (len : n = m + h)
    (T : Tableau κ) (edge : Adds ν.val μ.val b)
    (i : Fin (n+1)) (j : Fin m) (p : i.val = j.val) :
    eigen μ (corner v len T edge) i = eigen κ T j := by
  cases i using Fin.lastCases with
  | cast k => exact corner_before v len T edge k j p
  | last => simp only [Fin.val_last] at p; omega

/-- Star column in the actual Young block for a specified prefix tableau.
The lower diagram may be empty, as may the common strip. -/
theorem star (w : Valid s κ.val μ.val) (incl : κ.val ≤ ν.val)
    (edge : Adds ν.val μ.val b) (len : n = m + h) (T : Tableau κ) :
    let v := w.sub le_rfl edge.le incl
    normalization κ.val μ.val / normalization κ.val ν.val *
      (lifted v len T edge ⬝ᵥ vector w (show n + 1 = m + (h+1) by omega) T) =
      alpha ν.val μ.val * s.lastNumerator (v.labels (length_eq κ ν len)) (code s b) := by
  let v := w.sub le_rfl edge.le incl
  let k : n + 1 = m + (h+1) := by omega
  let U := corner v len T edge
  let u := eigen μ U
  let M := band m (n+1) h (len.ge.trans (Nat.le_succ n))
  let B := band m (n+1) (h+1) k.ge
  have last : B.slot (Fin.last h) = Fin.last n := Fin.ext len.symm
  obtain ⟨ρ,yρ⟩ := w.snoc v edge (length_eq κ μ k) (length_eq κ ν len)
  dsimp only
  rw [vector_eq w k T u (corner_prefix v len T edge)]
  exact normalized_star μ incl edge (length_eq κ ν len) B M (fun _ => rfl) s u
    _ _ _ ρ (by rw [last]; exact corner_last v len T edge)
    (physical s b) yρ (v.sorted _) (w.sorted _) (v.separated _) (w.separated _)
    Fin.revPerm (v.decreasing _) U (corner_word v len T edge M (fun _ => rfl))

variable {L : Shape (m+1)}

/-- Active column with no external filling, ordering, or gap hypotheses.
The two independently defined vectors agree with the interval vectors
computed using the common decreasing middle strip. -/
theorem active (v : Valid s κ.val ν.val) (w : Valid s L.val μ.val)
    (old : Adds κ.val L.val a) (incl : L.val ≤ ν.val) (edge : Adds ν.val μ.val b)
    (len : n = m + (h+1)) (T : Tableau κ) :
    let d := w.sub le_rfl edge.le incl
    let D := d.labels (length_eq L ν (show n = m + 1 + h by omega))
    normalization L.val μ.val / normalization κ.val ν.val *
      K μ ⟨m,by omega⟩ (lifted v len T edge)
        (vector w (show n + 1 = m + 1 + (h+1) by omega) (addLast old.le T)) =
      (alpha ν.val μ.val * s.lastNumerator D (code s b)) *
      (s.phase ^ h * (alpha κ.val L.val)⁻¹ * s.firstNumerator D (code s a)) /
      (content b - content a) := by
  let d := w.sub le_rfl edge.le incl
  let r : Fin n := ⟨m,by omega⟩
  let k : n + 1 = m + 1 + (h+1) := by omega
  let l : n = m + 1 + h := by omega
  let P : Tableau L := addLast old.le T
  let U := corner d l P edge
  let u := eigen μ U
  have before (i : Fin n) (j : Fin m) (p : i.val = j.val) : u i.castSucc = eigen κ T j := by
    have e := corner_before d l P edge i j.castSucc p
    simpa only [P,eigen,Tableau.content,addLast_box] using e
  have up : u r.castSucc = content a :=
    (corner_before d l P edge r (Fin.last m) rfl).trans
      ((Grid.edge_eq old.le T).trans (edge_content old))
  have uq : u (Fin.last n) = content b := corner_last d l P edge
  have ne : content b ≠ content a :=
    v.gap (Finset.mem_sdiff.mpr ⟨incl old.mem,old.fresh⟩) edge
  obtain ⟨π,xπ⟩ := v.cons d old (length_eq κ ν len) (length_eq L ν l)
  obtain ⟨ρ,yρ⟩ := w.snoc d edge (length_eq L μ k) (length_eq L ν l)
  dsimp only
  rw [vector_eq w k P u (corner_prefix d l P edge), lifted_eq v len T edge u before uq]
  exact normalized_active μ r len.symm old incl edge s u _ _ _ _ _ π ρ up uq
    (physical s a) (physical s b) ne xπ yρ (v.sorted _) (w.sorted _) (v.separated _)
    (w.separated _) (d.separated _) Fin.revPerm (d.decreasing _) U
    (corner_word d l P edge (middle r h len.symm) (fun _ => rfl))


section Inclusion

variable (v : Valid s κ.val ν.val) (len : n = m + h) (T : Tableau κ)
    (edge : Adds ν.val μ.val b)

private theorem word_last (τ : Perm (Fin h)) :
    (band m (n+1) h (len.ge.trans (Nat.le_succ n))).word s (eigen μ (corner v len T edge))
      (v.labels (length_eq κ ν len)) τ (Fin.last n) = Grid.edge edge.le := by
  have no : Fin.last n ∉ Set.range (band m (n+1) h (len.ge.trans (Nat.le_succ n))).slot := by
    rintro ⟨j,hj⟩
    have e : m + j.val = n := congrArg Fin.val hj
    omega
  exact (Function.extend_apply' _ _ _ no).trans (Grid.edge_eq edge.le (fill v len T))

private theorem word_cast (τ : Perm (Fin h)) (i : Fin n) :
    (band m (n+1) h (len.ge.trans (Nat.le_succ n))).word s (eigen μ (corner v len T edge))
      (v.labels (length_eq κ ν len)) τ i.castSucc =
    (band m n h len.ge).word s (eigen ν (fill v len T)) (v.labels (length_eq κ ν len)) τ i := by
  let A := band m n h len.ge
  let B := band m (n+1) h (len.ge.trans (Nat.le_succ n))
  have inc (j : Fin h) : (A.slot j).castSucc = B.slot j := rfl
  by_cases hi : i ∈ Set.range A.slot
  · obtain ⟨j,rfl⟩ := hi
    rw [inc, Interval.inside, Interval.inside]
  · have hn : i.castSucc ∉ Set.range B.slot := by
      rintro ⟨j,hj⟩
      exact hi ⟨j, Fin.castSucc_injective _ ((inc j).trans hj)⟩
    refine (Function.extend_apply' _ _ _ hn).trans (Eq.trans ?_ (Function.extend_apply' _ _ _ hi).symm)
    simp only [corner,eigen,Tableau.content,addLast_box]

/-- Branch inclusion carries precisely the same coefficients. -/
theorem lifted_apply (S : Tableau ν) :
    lifted v len T edge (addLast edge.le S) = vector v len T S := by
  unfold lifted vector restrict
  simp only [Function.comp_apply,Interval.amplitude]
  apply Finset.sum_congr rfl
  intro τ _
  apply if_congr _ rfl rfl
  constructor
  · intro eq
    funext i
    have e := (congrFun eq i.castSucc).trans (word_cast v len T edge τ i)
    simpa only [eigen,Tableau.content,addLast_box] using e
  · intro eq
    funext i
    cases i using Fin.lastCases with
    | last => exact (Grid.edge_eq edge.le S).trans (word_last v len T edge τ).symm
    | cast i =>
      rw [word_cast]
      simpa only [eigen,Tableau.content,addLast_box] using congrFun eq i

/-- Every other down branch has zero amplitude. -/
theorem lifted_other {F : Shape n} (f : F.val ≤ μ.val) (ne : F ≠ ν) (S : Tableau F) :
    lifted v len T edge (addLast f S) = 0 := by
  apply Finset.sum_eq_zero
  intro τ _
  apply if_neg
  intro eq
  have same : Grid.edge f = Grid.edge edge.le :=
    (Grid.edge_eq f S).symm.trans ((congrFun eq (Fin.last n)).trans (word_last v len T edge τ))
  have e := Grid.downY_injective μ (a₁ := ⟨F,f⟩) (a₂ := ⟨ν,edge.le⟩) same
  exact ne (congrArg Subtype.val e)

end Inclusion

end Fourier.Young.StripSeed
