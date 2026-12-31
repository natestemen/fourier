import Fourier.StaircaseStripBoxLayout

/-!
# Public-size reversible corner lookup

The same pair of circuits is used for every possible set of corner
records, every legal box and every unused slot. The metadata can
occupy an arbitrary common input bank.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Peel.Box
open Contents CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic Compare

variable {r n d w : ℕ}

def Refs.weaken (p : Refs n w) (a : ℕ) : Refs (n+a) w :=
  ⟨p.zero.castAdd a,Fin.castAdd a ∘ p.low,Fin.castAdd a ∘ p.high,
    Fin.castAdd a ∘ p.number,Fin.castAdd a ∘ p.base⟩

theorem Refs.weaken_ok (p : Refs n w) (x : Bits n) {R : Row} (h : p.Loaded x R)
    {a : ℕ} (y : Bits a) : (p.weaken a).Loaded (Fin.append x y) R := by
  have read (u : Word w n) : Fin.append x y ∘ (Fin.castAdd a ∘ u) = x ∘ u := by
    funext i
    simp only [Function.comp_apply,Fin.append_left]
  constructor <;> simp only [weaken,read,Fin.append_left,h.zero,h.lo,h.hi,h.row,h.base]

def Valid (F : Fin r → Row) (T : ℕ) (q : Cell) : Prop :=
  (∃ i, Found F T q i) ∨ (T = 0 ∧ q = (0,0) ∧ ∀ i, 0 < (F i).number)

variable (p : Fin r → Refs n w) (le : d ≤ w)

def forwards (le : d ≤ w) (i : Fin r) := ((p i).weaken w).push le (Fin.natAdd n)
def backwards (le : d ≤ w) (i : Fin r) := ((p i).weaken (d+d)).pull le
    (Fin.natAdd n ∘ Fin.castAdd d) (Fin.natAdd n ∘ Fin.natAdd d)

def circuit (le : d ≤ w) : Circuit (n+w+cost w+(d+d)) :=
  convert (Scan.circuit (forwards p le) (k := cost w) (fun _ => le_rfl))
    (Scan.circuit (backwards p le) (k := cost w) (fun _ => le_rfl))

theorem gates (le : d ≤ w) : (circuit p le).length ≤ r*(1023*w+120) := by
  rw [circuit,price]
  refine (Nat.add_le_add (Scan.gates _ _) (Scan.gates _ _)).trans ?_
  rw [← Nat.mul_add]
  apply Nat.mul_le_mul_left
  unfold cost Test.endAt
  omega

variable {F : Fin r → Row} {x : Bits n} {T : ℕ} {q : Cell}
  (loaded : ∀ i, (p i).Loaded x (F i)) (ok : Valid F T q)
  (size : T < 2^w) (row : q.1 < 2^d) (col : q.2 < 2^d)

include loaded ok size in
theorem push (y : Bits (d+d)) :
    let a := Fin.append x (Digit.binary w T)
    eval (Scan.circuit (forwards p le) (k := cost w) (fun _ => le_rfl))
      (EuclideanSpace.basisFun _ ℂ (layout (cost w) a y)) =
      EuclideanSpace.basisFun _ ℂ (layout (cost w) a (Scan.xs y (pair d q.1 q.2))) := by
  let v := Digit.binary w T
  have ht : value (Fin.append x v ∘ Fin.natAdd n) = T := by
    rw [show Fin.append x v ∘ Fin.natAdd n = v by funext; rw [Function.comp_apply,Fin.append_right]]
    exact Digit.binary_value _ _ size
  apply Scan.action (E := fun i => (F i).Hit T)
  · intro i
    apply Refs.push_ok _ le ((p i).weaken_ok x (loaded i) v) _ T q ht _ Iff.rfl
    · intro h
      rcases ok with ⟨j,H⟩|⟨e,_,_⟩
      · exact (H.row i).mpr ((H.hit i).mp h)
      · have := h.1; omega
    · intro h
      rcases ok with ⟨j,H⟩|⟨e,_,_⟩
      · rw [(H.hit i).mp h]; exact H.difference
      · have := h.1; omega
  · intro i j hi hj
    rcases ok with ⟨k,H⟩|⟨e,_,_⟩
    · exact ((H.hit i).mp hi).trans ((H.hit j).mp hj).symm
    · have := hi.1; omega
  · rcases ok with ⟨j,H⟩|⟨_,e,_⟩
    · exact .inl ⟨j,(H.hit j).mpr rfl⟩
    · right
      rw [e]
      funext i
      cases i using Fin.addCases <;> simp only [pair,Fin.append_left,Fin.append_right,Pack.zero]

include loaded ok row col in
theorem pull (y : Bits w) :
    let a := Fin.append x (pair d q.1 q.2)
    eval (Scan.circuit (backwards p le) (k := cost w) (fun _ => le_rfl))
      (EuclideanSpace.basisFun _ ℂ (layout (cost w) a y)) =
      EuclideanSpace.basisFun _ ℂ (layout (cost w) a (Scan.xs y (Digit.binary w T))) := by
  let v := pair d q.1 q.2
  have hr : value (Fin.append x v ∘ (Fin.natAdd n ∘ Fin.castAdd d)) = q.1 := by
    refine Eq.trans (congrArg value ?_) (Digit.binary_value d q.1 row)
    funext i
    simp only [Function.comp_apply,Fin.append_right,v,pair,Fin.append_left]
  have hc : value (Fin.append x v ∘ (Fin.natAdd n ∘ Fin.natAdd d)) = q.2 := by
    refine Eq.trans (congrArg value ?_) (Digit.binary_value d q.2 col)
    funext i
    simp only [Function.comp_apply,Fin.append_right,v,pair]
  apply Scan.action (E := fun i => (F i).number = q.1)
  · intro i
    apply Refs.pull_ok _ le ((p i).weaken_ok x (loaded i) v) _ _ q T hr hc _ Iff.rfl
    intro h
    rcases ok with ⟨j,H⟩|⟨_,e,pos⟩
    · rw [(H.row i).mp h]; exact H.difference
    · rw [e] at h; exact ((pos i).ne' h).elim
  · intro i j hi hj
    rcases ok with ⟨k,H⟩|⟨_,e,pos⟩
    · exact ((H.row i).mp hi).trans ((H.row j).mp hj).symm
    · rw [e] at hi; exact ((pos i).ne' hi).elim
  · rcases ok with ⟨j,H⟩|⟨e,_,_⟩
    · exact .inl ⟨j,(H.row j).mpr rfl⟩
    · exact .inr (e.symm ▸ Pack.zero _)

include loaded ok size row col in
theorem clean :
    eval (circuit p le)
      (EuclideanSpace.basisFun _ ℂ (layout (cost w) (Fin.append x (Digit.binary w T)) (fun _ => false))) =
      EuclideanSpace.basisFun _ ℂ (layout (cost w) (Fin.append x (fun _ : Fin w => false))
        (pair d q.1 q.2)) :=
  clear _ _ x _ _ (push p le loaded ok size) (pull p le loaded ok row col)

end Fourier.Staircase.Peel.Box
