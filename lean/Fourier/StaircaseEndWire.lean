import Fourier.StaircaseEndInspect

/-!
# One query into a bank with shared scratch

The input and destination embeddings are independent. An instruction
may write one blank field of the output bank while every other bit of
that bank retains its previous value.
-/

noncomputable section
namespace Fourier.Staircase.Profile.EdgeScan.Stream
open Sweep.Mobile.MeetingEdge CliffordT CliffordT.Boolean Exterior.Batch

variable {m n k d l r : ℕ}
abbrev left (m n : ℕ) := Cauchy.Control.front m n
def right (m n : ℕ) : Fin n ↪ Fin (m+n) := ⟨Fin.natAdd m,Fin.natAdd_injective _ _⟩

def together (u : Fin m ↪ Fin n) (v : Fin k ↪ Fin l) : Fin (m+k) ↪ Fin (n+l) :=
  join (u.trans (left _ _)) (v.trans (right _ _)) (by
    intro i j h
    have t : (u i).castAdd l = Fin.natAdd n (v j) := h
    have := congrArg Fin.val t
    simp only [Fin.val_castAdd,Fin.val_natAdd] at this
    omega)

theorem read (x : Bits n) (y : Bits l) (u : Fin m ↪ Fin n) (v : Fin k ↪ Fin l) :
    Fin.append x y ∘ together u v = Fin.append (x ∘ u) (y ∘ v) := by
  funext i
  cases i using Fin.addCases <;> simp [together,join,left,Cauchy.Control.front,right]

theorem same (x : Bits n) (y z : Bits l) (u : Fin m ↪ Fin n) (v : Fin k ↪ Fin l)
    (ok : SameOutside v y z) :
    SameOutside (together u v) (Fin.append x y) (Fin.append x z) := by
  intro j miss
  cases j using Fin.addCases with
  | left j => simp
  | right j =>
    rw [Fin.append_right,Fin.append_right]
    apply ok
    rintro ⟨i,rfl⟩
    exact miss ⟨i.natAdd m,by simp [together,join,right]⟩

theorem layout (x : Bits n) (y : Bits l) (k : ℕ) :
    Fin.append (Fin.append x (blank k)) y = Boolean.layout k x y := by
  funext i
  cases i using Fin.addCases with
  | right i => exact (Fin.append_right _ _ _).trans (layout_output _ _ i).symm
  | left i =>
    rw [Fin.append_left]
    cases i using Fin.addCases with
    | left i => exact (Fin.append_left _ _ _).trans (layout_input _ _ i).symm
    | right i => exact (Fin.append_right _ _ _).trans (layout_zero _ _ _ (by simp) (by simp)).symm

def write (u : Fin m ↪ Fin n) (v : Fin d ↪ Fin l) (A : Job m d) (fit : A.size ≤ k) :
    Circuit (n+k+l) :=
  place (together (together u (Function.Embedding.refl _)) v) (Port.Convert.oracle A fit)

theorem write_cost (u : Fin m ↪ Fin n) (v : Fin d ↪ Fin l) (A : Job m d) (fit : A.size ≤ k) :
    (write u v A fit).length ≤ 30*A.size+d := by
  rw [write,place_length]
  exact Program.oracle_gates_le _ _ _

theorem write_at (u : Fin m ↪ Fin n) (v : Fin d ↪ Fin l) (A : Job m d) (fit : A.size ≤ k)
    (x : Bits n) (y z : Bits l) (off : SameOutside v y z) (clear : y ∘ v = blank _)
    (hit : A.program.answer A.output (x ∘ u) = z ∘ v) :
    eval (write u v A fit) (ket (Fin.append (Fin.append x (blank k)) y)) =
      ket (Fin.append (Fin.append x (blank k)) z) := by
  apply place_basis
  · exact same _ _ _ _ _ off
  rw [read,read,read,read,clear]
  change eval _ (ket (Fin.append (Fin.append (x ∘ u) (blank k)) (blank d))) =
    ket (Fin.append (Fin.append (x ∘ u) (blank k)) (z ∘ v))
  rw [layout,layout]
  exact Port.Convert.action _ _ _ _ hit

def replicate (n : ℕ) : Job n n := ⟨0,.nil,id⟩

def preserve (r : ℕ) (C : Circuit n) := place (left n r) C

theorem preserve_cost (r : ℕ) (C : Circuit n) : (preserve r C).length = C.length :=
  place_length _ _

theorem preserve_at (C : Circuit n) (x y : Bits n) (z : Bits r) (act : eval C (ket x) = ket y) :
    eval (preserve r C) (ket (Fin.append x z)) = ket (Fin.append y z) := by
  change eval (preserve r C) (Exterior.Batch.ket (Fin.append x z)) = Exterior.Batch.ket (Fin.append y z)
  rw [← Cauchy.Control.basis,← Cauchy.Control.basis,preserve,
    Cauchy.Control.place_run z C,act]

end Fourier.Staircase.Profile.EdgeScan.Stream
