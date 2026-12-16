import Fourier.TableauCuts

/-!
# Total four-shape weights

The two input shapes and the two output shapes determine the event,
including which letter was a star. Extend its coefficient by zero for
invalid cuts. This lets a product run over the original two tableaux,
without selecting admissible intermediate shapes in advance.
-/

noncomputable section
open scoped Classical
namespace Fourier.Young.SignedInduction
open Contents Strip StripSeed PieriDetour PieriProjection

variable {s : Orientation} {m n : ℕ} {κ : Shape m} {ν : Shape n} {μ : Shape (n+1)}
  {L : Shape (m+1)} {a b : Cell}

private theorem adds_unique {A B : YoungDiagram} (h : Adds A B a) (k : Adds A B b) :
    a = b := by
  have mem := h.mem
  rw [k.cells, Finset.mem_insert] at mem
  exact mem.resolve_right h.fresh

theorem determined {x y : PieriEvent s}
    (k : x.κ = y.κ) (l : x.L = y.L) (v : x.ν = y.ν) (w : x.μ = y.μ) : x = y := by
  rcases x with ⟨A,B,C,D,i,j,hi,hj,u,z⟩
  rcases y with ⟨A',B',C',D',i',j',hi',hj',u',z'⟩
  dsimp only at k l v w
  subst A' B' C' D'
  have eb := adds_unique hj hj'
  subst j'
  have ea : i = i' := by
    cases i <;> cases i' <;> dsimp only at hi hi'
    · rfl
    · have hc := hi'.card
      rw [hi] at hc
      omega
    · have hc := hi.card
      rw [hi'] at hc
      omega
    · exact congrArg some (adds_unique hi hi')
  subst i'
  rfl

def Matches (A B C D : YoungDiagram) (x : PieriEvent s) : Prop :=
  x.κ = A ∧ x.L = B ∧ x.ν = C ∧ x.μ = D

def weight (s : Orientation) (A B C D : YoungDiagram) : ℝ :=
  if h : ∃ x : PieriEvent s, Matches A B C D x then h.choose.coeff else 0

theorem weight_eq (x : PieriEvent s) : weight s x.κ x.L x.ν x.μ = x.coeff := by
  have h : ∃ y : PieriEvent s, Matches x.κ x.L x.ν x.μ y := ⟨x,rfl,rfl,rfl,rfl⟩
  rw [weight, dif_pos h]
  obtain ⟨k,l,v,w⟩ := h.choose_spec
  rw [determined k l v w]

theorem weight_valid {A B C D : YoungDiagram} (hw : weight s A B C D ≠ 0) :
    Valid s A C ∧ Valid s B D := by
  unfold weight at hw
  split at hw
  · rename_i h
    obtain ⟨x,rfl,rfl,rfl,rfl⟩ := h
    exact ⟨x.src,x.dst⟩
  · contradiction

def entry (s : Orientation) (T : Tableau κ) (U : Tableau ν) (p : GroupN n) : ℝ :=
  if v : Valid s κ.val ν.val then
    column v (Nat.add_sub_of_le (show m ≤ n by
      rw [← κ.property, ← ν.property]
      exact Finset.card_le_card v.le)).symm T p U
  else 0

theorem entry_valid (v : Valid s κ.val ν.val) {h : ℕ} (len : n = m+h)
    (T : Tableau κ) (U : Tableau ν) (p : GroupN n) :
    entry s T U p = column v len T p U := by
  rw [entry, dif_pos v]
  obtain rfl : h = n - m := by omega
  rfl

theorem entry_star (s : Orientation) (le : m ≤ n) (f : Adds ν.val μ.val b)
    (T : Tableau κ) (U : Tableau ν) (p : GroupN n) :
    entry s T (addLast f.le U)
      (fixLast p) =
      weight s κ.val κ.val ν.val μ.val * entry s T U p := by
  have len := (Nat.add_sub_of_le le).symm
  by_cases w : Valid s κ.val μ.val
  · rw [entry_valid w (show n+1 = m+(n-m+1) by omega)]
    by_cases v : Valid s κ.val ν.val
    · rw [entry_valid v len, show weight s κ.val κ.val ν.val μ.val = _
        from weight_eq (starStep v w f)]
      exact congrFun (star_recurrence v w f len T p) U
    · rw [entry, dif_neg v, mul_zero]
      exact congrFun (star_zero v w f len T p) U
  · have z : weight s κ.val κ.val ν.val μ.val = 0 :=
      Classical.byContradiction fun nz => w (weight_valid nz).2
    rw [entry, dif_neg w, z, zero_mul]

theorem entry_old (s : Orientation) (le : m ≤ n) (e : Adds κ.val L.val a) (f : Adds ν.val μ.val b)
    (T : Tableau κ) (U : Tableau ν) (p : GroupN n) :
    entry s (addLast e.le T) (addLast f.le U)
      (fixLast p * PieriMove.move ⟨m,Nat.lt_succ_of_le le⟩) =
      weight s κ.val L.val ν.val μ.val * entry s T U p := by
  have len := (Nat.add_sub_of_le le).symm
  by_cases w : Valid s L.val μ.val
  · rw [entry_valid w (show n+1 = m+1+(n-m) by omega)]
    by_cases v : Valid s κ.val ν.val
    · rw [entry_valid v len, show weight s κ.val L.val ν.val μ.val = _
        from weight_eq (oldStep v w e f)]
      exact congrFun (old_recurrence v w e f len T p) U
    · rw [entry, dif_neg v, mul_zero]
      exact congrFun (old_zero v w e f len T p) U
  · have z : weight s κ.val L.val ν.val μ.val = 0 :=
      Classical.byContradiction fun nz => w (weight_valid nz).2
    rw [entry, dif_neg w, z, zero_mul]

end Fourier.Young.SignedInduction
