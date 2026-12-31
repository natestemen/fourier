import Fourier.StaircaseFourierIndexLayout

/-!
# One save, restoration, or ranked change of index

The two Fourier requests both act on the public register of capacity u.
The changed name is implemented once between them. When a permutation
action is classical, a literal local word can replace its child request.
-/
noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Staircase.Transform.Index
open CliffordT Young Contents Carrier.Circuit RectangleSchedule.UnitGrid

variable {ι : Type} [Fintype ι] {m p q u N : ℕ}
namespace Family
variable {F : Family ι u} {n d : ℕ}

namespace Digits
variable (L : Digits F m p n d) (V : F.Wave m)

abbrev Codeword (F : Family ι u) (m p n d : ℕ) := F.Labels ↪ Bits (wires m p n d u)
abbrev fq (u : ℕ) : Call := ⟨.fourier,u,u⟩
abbrev pq (u N : ℕ) : Call := ⟨.perm,u,N⟩

def transform (a : Codeword F m p n d) :
    Block p (L.action V) ((Code.encode a).comp V.exposed) [fq u] 0 0 :=
  .invoke p _ _ _

abbrev Control (N g : ℕ) := Block p (L.ready V) (L.action V) [pq u N] g 0

def quantum (N : ℕ) : L.Control V N 0 := .invoke _ _ _ _

def classical (N : ℕ) (U : Circuit (wires m p n d u))
    (h : ∀ x, eval U (L.ready V x) = L.action V x) : L.Control V N U.length :=
  (Block.exactWord p U h).limit List.nil_subperm le_rfl le_rfl

variable (K : Synthesis.Routine) {g h : ℕ}

def combine {x y z h : Image m q} {B : ℕ}
    (load : Block p x y [] B 1) (ctrl : Block p y z [pq u N] g 0)
    (fourier : Block p z h [fq u] 0 0) :
    Block p x h (extraction N u).reverse (B+g) 1 :=
  (load.thenDo ctrl).thenDo fourier

def half (C : L.Control V N g) (a : Codeword F m p n d) :
    Block p (L.initial V) ((Code.encode a).comp V.exposed)
      (extraction N u).reverse (bill K d u m p+g) 1 :=
  combine (L.block V K) C (L.transform V a)

def changeIndex (C : L.Control V N g) (D : L.Control V.changed N h)
    (a z : Codeword F m p n d) (U : Circuit (wires m p n d u))
    (literal : ∀ i, eval U (Routing.ket (a (F.rename i))) = Routing.ket (z i)) :
    Block p (L.initial V) (L.initial V.changed) (pair N u)
      (bill K d u m p + g + U.length + (bill K d u m p + h)) 2 := by
  let front := L.half V K C a
  let middle := V.middle p a z U literal
  let back := (L.half V.changed K D z).adjoint
  refine ((front.thenDo middle).thenDo back).limit ?_ le_rfl le_rfl
  simp only [List.append_nil,pair]
  exact (List.Subperm.refl _).append (List.reverse_perm _).subperm

def indexRate (K : Synthesis.Routine) (B : ℕ) := 2*digitRate K + B

theorem cost (hu : u ≤ m) (hd : d ≤ sizeBits m) {g' B : ℕ}
    (extra : g+h+g' ≤ B*u*(sizeBits m+p)^7) :
    bill K d u m p+g+g'+(bill K d u m p+h) ≤ indexRate K B*u*(sizeBits m+p)^7 := by
  have dh : 1 ≤ sizeBits m+p := by unfold sizeBits;omega
  have le := (digit_bill K hu hd p).trans
    (Nat.mul_le_mul_left _ (Nat.pow_le_pow_right dh (by decide : 6 ≤ 7)))
  unfold indexRate
  linarith only [extra,le]

end Digits
end Family
end Fourier.Staircase.Transform.Index
