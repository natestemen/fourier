import Fourier.StaircaseStripRates

/-!
# Static relabeling of the output wires

A simultaneous interchange of two disjoint fields is used only to
rename the gates. It contributes no gates or error.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Peel
open CliffordT CliffordT.Rotation Equiv

structure Ports (d n : ℕ) where
  left : Fin d ↪ Fin n
  right : Fin d ↪ Fin n
  apart : ∀ i j, left i ≠ right j

namespace Ports
variable {n d : ℕ} (P : Ports d n)

def remap : Fin n → Fin n :=
  Function.extend P.left P.right (Function.extend P.right P.left id)

theorem first (j : Fin d) : P.remap (P.left j) = P.right j :=
  P.left.injective.extend_apply _ _ _

theorem last (j : Fin d) : P.remap (P.right j) = P.left j := by
  have ne : P.right j ∉ Set.range P.left := fun ⟨i,e⟩ => P.apart i j e
  rw [remap,Function.extend_apply' _ _ _ ne]
  exact P.right.injective.extend_apply _ _ _

theorem other (i : Fin n) (l : i ∉ Set.range P.left) (r : i ∉ Set.range P.right) :
    P.remap i = i := by
  rw [remap,Function.extend_apply' _ _ _ l,Function.extend_apply' _ _ _ r]; rfl

theorem twice : Function.Involutive P.remap := by
  intro i
  by_cases l : i ∈ Set.range P.left
  · obtain ⟨j,rfl⟩ := l
    rw [first,last]
  by_cases r : i ∈ Set.range P.right
  · obtain ⟨j,rfl⟩ := r
    rw [last,first]
  rw [other _ _ l r,other _ _ l r]

def perm : Perm (Fin n) := ⟨P.remap,P.remap,P.twice,P.twice⟩
def move := Digit.reindex P.perm.symm
def renamed (U : Unitary n) := (P.move.trans U).trans P.move.symm
def placeAt (g : Circuit n) := place P.perm.toEmbedding g

theorem length (g : Circuit n) : (P.placeAt g).length = g.length := place_length _ _

theorem close {g : Circuit n} {U : Unitary n} {δ : ℝ} (h : Switch.Close g U δ) :
    Switch.Close (P.placeAt g) (P.renamed U) δ := by
  intro ψ
  rw [← P.move.isometry.dist_eq,renamed,LinearIsometryEquiv.trans_apply,
    LinearIsometryEquiv.trans_apply,P.move.apply_symm_apply]
  have e : P.move (eval (P.placeAt g) ψ) = eval g (P.move ψ) := Digit.permuted P.perm _ _
  rw [e,← P.move.norm_map ψ]
  exact h _

theorem basis (x : Bits n) :
    P.move (Exterior.Batch.ket x) = Exterior.Batch.ket (x ∘ P.remap) := by
  ext y
  have eq : y ∘ P.perm.symm = x ↔ y = x ∘ P.remap :=
    (Digit.packets P.perm).symm_apply_eq
  rw [move,Digit.reindex_apply,Exterior.Batch.ket,Exterior.Batch.ket,
    EuclideanSpace.basisFun_apply,EuclideanSpace.basisFun_apply,PiLp.single_apply,
    PiLp.single_apply,if_congr eq rfl rfl]

variable {q : ℕ} (fit : n ≤ q)

def lift : Ports d q where
  left := P.left.trans (Source.wires fit)
  right := P.right.trans (Source.wires fit)
  apart i j := (Source.wires fit).injective.ne (P.apart i j)

theorem higher (x : Bits n) :
    Source.pad fit x ∘ (P.lift fit).remap = Source.pad fit (x ∘ P.remap) := by
  funext j
  by_cases l : j ∈ Set.range (P.lift fit).left
  · obtain ⟨i,rfl⟩ := l
    rw [Function.comp_apply,first]
    exact (Source.pad_wire fit x (P.right i)).trans ((congrArg x (P.first i)).symm.trans
      (Source.pad_wire fit (x ∘ P.remap) (P.left i)).symm)
  by_cases r : j ∈ Set.range (P.lift fit).right
  · obtain ⟨i,rfl⟩ := r
    rw [Function.comp_apply,last]
    exact (Source.pad_wire fit x (P.left i)).trans ((congrArg x (P.last i)).symm.trans
      (Source.pad_wire fit (x ∘ P.remap) (P.right i)).symm)
  rw [Function.comp_apply,other _ _ l r]
  by_cases h : j.val < n
  · let t : Fin n := ⟨j,h⟩
    have e : Source.wires fit t = j := Fin.ext rfl
    have lt : t ∉ Set.range P.left := by
      rintro ⟨i,hi⟩
      exact l ⟨i,(congrArg (Source.wires fit) hi).trans e⟩
    have rt : t ∉ Set.range P.right := by
      rintro ⟨i,hi⟩
      exact r ⟨i,(congrArg (Source.wires fit) hi).trans e⟩
    rw [← e,Source.pad_wire,Source.pad_wire,Function.comp_apply,other _ _ lt rt]
  · simp [Source.pad,h]

theorem move_digit {u : ℕ} (h : n ≤ n+u+1) (x : Bits n) :
    (P.lift h).move (Digit.ket u x false) = Digit.ket u (x ∘ P.remap) false := by
  rw [Sign.padded _ h,Sign.padded _ h,basis,higher]

end Ports
end Fourier.Staircase.Peel
